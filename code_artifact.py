import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import time
import sys
import os

# 尝试导入 matplotlib 用于生成 10 年趋势通道与回撤可视化图表（若未安装则自动降级跳过绘图）
try:
    import matplotlib
    matplotlib.use("Agg")  # 使用无界面后端，兼容服务器与后台运行
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# 定义美股核心大盘指数及宏观基准指标（新增 10年期美债收益率 ^TNX 用于动态锚定合理 PE）
INDICES = {
    "^GSPC": "标普500指数 (S&P 500)",
    "^DJI":  "道琼斯工业平均指数 (Dow Jones)",
    "^IXIC": "纳斯达克综合指数 (NASDAQ)",
    "^RUT":  "罗素2000指数 (Russell 2000)",
    "^VIX":  "恐慌指数 (CBOE VIX)",
    "^TNX":  "10年期美债收益率 (10Y Yield %)"
}

# 定义指数或个股对应的估值代理及基准估值中枢（基于 10Y 美债收益率 4.0% 的中性利率基准）
INDEX_PROXY_CONFIG = {
    "^GSPC": {"name": "标普500指数 (S&P 500)", "etf": "SPY",  "is_stock": False, "pe_mid": 21.0, "pe_high": 26.0, "pe_low": 16.5, "cagr_mid": 10.0},
    "^IXIC": {"name": "纳斯达克综合指数 (NASDAQ)", "etf": "QQQ",  "is_stock": False, "pe_mid": 26.0, "pe_high": 33.0, "pe_low": 20.0, "cagr_mid": 13.0},
    "^DJI":  {"name": "道琼斯工业平均指数 (Dow Jones)", "etf": "DIA",  "is_stock": False, "pe_mid": 19.0, "pe_high": 24.0, "pe_low": 15.0, "cagr_mid": 9.0},
    "^RUT":  {"name": "罗素2000指数 (Russell 2000)", "etf": "IWM",  "is_stock": False, "pe_mid": 22.0, "pe_high": 28.0, "pe_low": 16.0, "cagr_mid": 9.5},
    "NVDA":  {"name": "英伟达 (NVIDIA Corp.)", "etf": "NVDA", "is_stock": True,  "pe_mid": 38.0, "pe_high": 55.0, "pe_low": 25.0, "cagr_mid": 25.0},
    "AAPL":  {"name": "苹果 (Apple Inc.)", "etf": "AAPL", "is_stock": True,  "pe_mid": 28.0, "pe_high": 36.0, "pe_low": 21.0, "cagr_mid": 15.0},
    "MSFT":  {"name": "微软 (Microsoft Corp.)", "etf": "MSFT", "is_stock": True,  "pe_mid": 31.0, "pe_high": 40.0, "pe_low": 24.0, "cagr_mid": 18.0},
    "GOOGL": {"name": "谷歌 (Alphabet Inc.)", "etf": "GOOGL","is_stock": True,  "pe_mid": 23.0, "pe_high": 30.0, "pe_low": 17.0, "cagr_mid": 16.0},
    "AMZN":  {"name": "亚马逊 (Amazon.com Inc.)", "etf": "AMZN", "is_stock": True,  "pe_mid": 35.0, "pe_high": 50.0, "pe_low": 24.0, "cagr_mid": 18.0},
    "META":  {"name": "Meta Platforms", "etf": "META", "is_stock": True,  "pe_mid": 24.0, "pe_high": 32.0, "pe_low": 17.0, "cagr_mid": 18.0},
    "TSLA":  {"name": "特斯拉 (Tesla Inc.)", "etf": "TSLA", "is_stock": True,  "pe_mid": 55.0, "pe_high": 85.0, "pe_low": 35.0, "cagr_mid": 25.0},
}


def get_display_name(symbol: str, custom_name: Optional[str] = None) -> str:
    """获取指数或个股的中文显示名称"""
    if symbol in INDICES:
        return INDICES[symbol]
    if symbol in INDEX_PROXY_CONFIG:
        return INDEX_PROXY_CONFIG[symbol]["name"]
    if custom_name:
        return f"{custom_name} ({symbol})"
    return symbol


def clean_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗函数：
    1. 扁平化新版 yfinance 返回的双层 MultiIndex 列名，修复导出 CSV 前三行表头错乱问题。
    2. 剔除全空交易日行并标准化日期索引。
    """
    if df is None or df.empty:
        return pd.DataFrame()
    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
    cleaned.columns.name = None
    cleaned.index.name = "Date"
    cleaned = cleaned.dropna(how="all")
    return cleaned


def calc_smooth_score(value: float, low_bound: float, mid_bound: float, high_bound: float, max_points: float) -> float:
    """
    连续分段线性插值打分函数：消除传统阶梯打分的突变跳跃问题
    - value <= low_bound  -> 得分接近 0 (低估)
    - value == mid_bound  -> 得分为 max_points * 0.5 (合理中枢)
    - value >= high_bound -> 得分为 max_points (高估)
    """
    xp = [low_bound, mid_bound, high_bound]
    fp = [0.05 * max_points, 0.50 * max_points, max_points]
    return float(np.interp(value, xp, fp))


def fetch_index_data(symbol: str, name: str) -> dict:
    """获取单个指数或宏观指标的最新行情数据"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        if hist.empty or len(hist) < 2:
            return {"name": name, "symbol": symbol, "status": "数据不足", "price": None}

        latest_day = hist.iloc[-1]
        prev_day = hist.iloc[-2]

        current_price = float(latest_day["Close"])
        prev_close = float(prev_day["Close"])
        open_price = float(latest_day["Open"])
        high_price = float(latest_day["High"])
        low_price = float(latest_day["Low"])
        volume = int(latest_day["Volume"]) if not pd.isna(latest_day["Volume"]) else 0

        change = current_price - prev_close
        change_pct = (change / prev_close) * 100 if prev_close != 0 else 0.0
        data_date = hist.index[-1].strftime("%Y-%m-%d")

        return {
            "name": name,
            "symbol": symbol,
            "status": "正常",
            "date": data_date,
            "price": current_price,
            "prev_close": prev_close,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "change": change,
            "change_pct": change_pct,
            "volume": volume
        }
    except Exception as e:
        return {"name": name, "symbol": symbol, "status": f"获取失败: {str(e)}", "price": None}


def fetch_historical_and_info(symbol: str, period: str = "10y", interval: str = "1d") -> Tuple[Optional[pd.DataFrame], dict]:
    """
    并发工作单元：一次性拉取指定标的的 10 年历史 K 线与基本面信息（包含 PE / Forward PE / PEG）
    """
    proxy_cfg = INDEX_PROXY_CONFIG.get(symbol, {})
    proxy_etf = proxy_cfg.get("etf", symbol)

    hist_df = None
    info_dict = {}

    try:
        raw_df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
        hist_df = clean_ohlcv_df(raw_df)
    except Exception:
        hist_df = None

    try:
        info_dict = yf.Ticker(proxy_etf).info or {}
    except Exception:
        info_dict = {}

    return hist_df, info_dict


def generate_valuation_chart(
    hist_df: pd.DataFrame,
    valuation: dict,
    output_dir: str = "."
) -> Optional[str]:
    """
    生成 10 年对数趋势通道 + MA200 + 历史高点回撤双子图看板，并保存为 PNG 文件
    """
    if not HAS_MATPLOTLIB or hist_df is None or hist_df.empty or valuation.get("status") != "正常":
        return None

    try:
        symbol = valuation["symbol"]
        clean_sym = symbol.replace("^", "")
        chart_filename = f"{clean_sym}_10y_valuation_chart.png"
        chart_path = os.path.join(output_dir, chart_filename)

        close_series = hist_df["Close"].dropna()
        dates = close_series.index
        prices = close_series.values
        x_idx = np.arange(len(prices))

        # 拟合对数线性回归趋势通道（中轨、+1.5倍标准差上轨、-1.5倍标准差下轨）
        log_prices = np.log(prices)
        slope, intercept = np.polyfit(x_idx, log_prices, 1)
        trend_log = slope * x_idx + intercept
        residual_std = np.std(log_prices - trend_log)

        mid_band = np.exp(trend_log)
        upper_band = np.exp(trend_log + 1.5 * residual_std)
        lower_band = np.exp(trend_log - 1.5 * residual_std)

        # 计算 200 日均线与历史累计最高点回撤序列
        ma200_series = close_series.rolling(window=200, min_periods=50).mean()
        running_max = close_series.cummax()
        drawdown_series = ((close_series - running_max) / running_max) * 100.0

        # 创建双子图画布
        plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [3, 1.15]}, sharex=True
        )
        fig.patch.set_facecolor("#FFFFFF")

        # 主图：对数坐标价格走势与趋势通道
        ax1.plot(dates, prices, color="#1E293B", linewidth=1.4, label=f"{symbol} Close (${valuation['current_price']:,.2f})")
        ax1.plot(dates, ma200_series, color="#F59E0B", linewidth=1.1, linestyle="--", label=f"MA200 (${valuation['ma200']:,.2f})")
        ax1.plot(dates, mid_band, color="#2563EB", linewidth=1.2, linestyle="-.", label="10Y Log-Trend Mid")
        ax1.fill_between(dates, lower_band, upper_band, color="#3B82F6", alpha=0.12, label="±1.5σ Trend Channel")

        ax1.set_yscale("log")
        ax1.yaxis.set_major_formatter(plt.ScalarFormatter())
        ax1.yaxis.set_minor_formatter(plt.NullFormatter())
        ax1.set_ylabel("Price (Log Scale, USD)", fontsize=10, fontweight="bold", color="#334155")
        ax1.set_title(
            f"{symbol} - 10Y Log-Trend Channel & Valuation Score: {valuation['score']}/100 "
            f"(Channel Pct: {valuation['trend_percentile_10y']:.1f}% | MA200 Dev: {valuation['ma200_dev']:+.1f}%)",
            fontsize=12, fontweight="bold", color="#0F172A", pad=12
        )
        ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        ax1.grid(True, which="both", linestyle=":", alpha=0.6)

        # 副图：历史峰值回撤曲线 (Drawdown %)
        ax2.fill_between(dates, drawdown_series, 0, color="#EF4444", alpha=0.28)
        ax2.plot(dates, drawdown_series, color="#DC2626", linewidth=1.0, label=f"Drawdown (Current: {valuation['drawdown_from_high']:.1f}%)")
        ax2.set_ylabel("Drawdown (%)", fontsize=10, fontweight="bold", color="#334155")
        ax2.set_xlabel("Date", fontsize=10, color="#334155")
        ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        ax2.grid(True, linestyle=":", alpha=0.6)

        ax2.xaxis.set_major_locator(mdates.YearLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return chart_filename
    except Exception as e:
        print(f"⚠️ 生成 {valuation.get('symbol', '')} 图表失败: {e}")
        return None


def evaluate_market_valuation(
    hist_df: pd.DataFrame,
    symbol: str = "NVDA",
    ticker_info: Optional[dict] = None,
    tnx_yield: Optional[float] = None,
    vix_level: Optional[float] = None
) -> dict:
    """
    【升级版宏观+基本面+量价多因子动态估值模型】
    核心特性：
    1. 宏观利率动态锚定（股债性价比 ERP）：根据 10年期美债收益率 (^TNX) 动态呼吸调整合理 PE 中枢。
    2. 差异化权重 + PEG 成长性修正：个股基本面融合 Trailing PE、Forward PE 与 PEG 比率。
    3. 去趋势对数通道分位：剔除 10 年复利斜率后的残差分位，避免长牛资产永久处于高位分位。
    4. VIX 恐慌指数择时联动：结合市场恐慌/自满情绪修正买卖策略建议。
    """
    if hist_df is None or hist_df.empty:
        return {"status": "数据不足，无法评估"}

    ticker_info = ticker_info or {}
    short_name = ticker_info.get("shortName") or ticker_info.get("longName")
    index_name = get_display_name(symbol, custom_name=short_name)

    proxy_cfg = INDEX_PROXY_CONFIG.get(
        symbol,
        {"name": index_name, "etf": symbol, "is_stock": True, "pe_mid": 25.0, "pe_high": 35.0, "pe_low": 18.0, "cagr_mid": 12.0}
    )
    proxy_etf = proxy_cfg["etf"]
    is_stock = proxy_cfg.get("is_stock", True)
    base_pe_mid = proxy_cfg["pe_mid"]
    base_pe_high = proxy_cfg["pe_high"]
    base_pe_low = proxy_cfg["pe_low"]
    cagr_mid = proxy_cfg["cagr_mid"]

    # --- 宏观利率动态锚定合理 PE 区间（以 10Y 美债 4.0% 为中性利率基准） ---
    rate_adj_factor = 1.0
    if tnx_yield is not None and 0.5 <= tnx_yield <= 12.0:
        # 利率每高于 4.0% 1个百分点，合理估值中枢下调约 6%（限制在 0.80 ~ 1.25 倍之间）
        rate_adj_factor = float(np.clip(1.0 - (tnx_yield - 4.0) * 0.06, 0.80, 1.25))

    pe_mid = round(base_pe_mid * rate_adj_factor, 2)
    pe_high = round(base_pe_high * rate_adj_factor, 2)
    pe_low = round(base_pe_low * rate_adj_factor, 2)

    # 提取收盘价序列
    close_series = hist_df["Close"].dropna()
    current_price = float(close_series.iloc[-1])
    start_price_10y = float(close_series.iloc[0])
    high_10y = float(close_series.max())
    low_10y = float(close_series.min())
    median_10y = float(close_series.median())
    drawdown_from_high = ((current_price - high_10y) / high_10y) * 100.0

    # 1. 原始 10 年价格分位数 vs 对数线性趋势通道残差分位数
    raw_percentile_10y = float((close_series <= current_price).mean() * 100)
    x_idx = np.arange(len(close_series))
    log_prices = np.log(close_series.values)
    slope, intercept = np.polyfit(x_idx, log_prices, 1)
    trend_log_prices = slope * x_idx + intercept
    residuals = log_prices - trend_log_prices
    trend_percentile_10y = float((residuals <= residuals[-1]).mean() * 100)
    trend_channel_dev = (np.exp(residuals[-1]) - 1) * 100

    # 2. 均线及乖离率
    ma200 = float(close_series.tail(200).mean())
    ma200_dev = ((current_price - ma200) / ma200) * 100

    ma1000 = float(close_series.tail(1000).mean()) if len(close_series) >= 1000 else float(close_series.mean())
    ma1000_dev = ((current_price - ma1000) / ma1000) * 100

    # 3. 过去 10 年复合年化收益率 (CAGR)
    years = len(close_series) / 252.0
    cagr_10y = ((current_price / start_price_10y) ** (1 / years) - 1) * 100 if years > 0 else 0.0

    # 4. 提取基本面估值指标 (Trailing PE / Forward PE / PEG)
    raw_t_pe = ticker_info.get("trailingPE")
    raw_f_pe = ticker_info.get("forwardPE")
    raw_peg = ticker_info.get("pegRatio") or ticker_info.get("trailingPegRatio")

    trailing_pe = float(raw_t_pe) if isinstance(raw_t_pe, (int, float)) and raw_t_pe > 0 else None
    forward_pe = float(raw_f_pe) if isinstance(raw_f_pe, (int, float)) and raw_f_pe > 0 else None
    peg_ratio = float(raw_peg) if isinstance(raw_peg, (int, float)) and 0 < raw_peg < 15 else None

    # --- 动态差异化权重分配 (总分 100 分) ---
    if is_stock:
        weights = {"pe": 40.0, "trend": 20.0, "ma": 25.0, "momentum": 15.0}
    else:
        weights = {"pe": 35.0, "trend": 25.0, "ma": 25.0, "momentum": 15.0}

    reasons = []
    target_label = "该股" if is_stock else "该指数"
    pe_source_label = f"{symbol} 自身" if is_stock else f"参考 {proxy_etf}"

    # ================= 维度 1: 基本面估值维度 (PE 混合 + PEG + 利率锚定) =================
    effective_pe = None
    if trailing_pe is not None and forward_pe is not None:
        effective_pe = 0.4 * trailing_pe + 0.6 * forward_pe
    elif trailing_pe is not None:
        effective_pe = trailing_pe
    elif forward_pe is not None:
        effective_pe = forward_pe

    if effective_pe is not None:
        raw_pe_score = calc_smooth_score(effective_pe, pe_low, pe_mid, pe_high, weights["pe"])
        # 若为个股且存在有效 PEG，将 PEG 得分以 30% 权重融入基本面维度
        if is_stock and peg_ratio is not None:
            peg_score = calc_smooth_score(peg_ratio, 0.85, 1.50, 2.50, weights["pe"])
            score_pe = 0.70 * raw_pe_score + 0.30 * peg_score
        else:
            score_pe = raw_pe_score

        fwd_note = f" / 远期PE **{forward_pe:.2f}x**" if forward_pe else ""
        peg_note = f" / PEG **{peg_ratio:.2f}**" if peg_ratio else ""
        rate_note = f"（已按10Y美债 {tnx_yield:.2f}% 动态校准中枢至 **{pe_mid:.1f}x**）" if tnx_yield is not None else f"（历史中枢 {pe_mid:.1f}x）"

        if effective_pe >= pe_high:
            reasons.append(f"【基本面 {score_pe:.1f}/{weights['pe']:.0f}分】{pe_source_label}滚动PE **{trailing_pe or 0:.2f}x**{fwd_note}{peg_note}，加权PE(**{effective_pe:.2f}x**)显著高于动态中枢{rate_note}，估值偏贵。")
        elif effective_pe >= pe_mid:
            reasons.append(f"【基本面 {score_pe:.1f}/{weights['pe']:.0f}分】{pe_source_label}滚动PE **{trailing_pe or 0:.2f}x**{fwd_note}{peg_note}，加权PE(**{effective_pe:.2f}x**)略高于动态中枢{rate_note}，处于合理偏高区间。")
        elif effective_pe >= pe_low:
            reasons.append(f"【基本面 {score_pe:.1f}/{weights['pe']:.0f}分】{pe_source_label}滚动PE **{trailing_pe or 0:.2f}x**{fwd_note}{peg_note}，加权PE(**{effective_pe:.2f}x**)贴近动态中枢{rate_note}，估值合理。")
        else:
            reasons.append(f"【基本面 {score_pe:.1f}/{weights['pe']:.0f}分】{pe_source_label}滚动PE **{trailing_pe or 0:.2f}x**{fwd_note}{peg_note}，加权PE(**{effective_pe:.2f}x**)显著低于动态中枢{rate_note}，具备高安全边际。")
    else:
        scale_factor = 100.0 / (100.0 - weights["pe"])
        weights["trend"] *= scale_factor
        weights["ma"] *= scale_factor
        weights["momentum"] *= scale_factor
        score_pe = 0.0
        reasons.append(f"【基本面】暂未获取到 {proxy_etf} 实时市盈率，已自动启用纯量价三因子动态权重模型。")

    # ================= 维度 2: 10年对数趋势通道分位 =================
    score_trend = calc_smooth_score(trend_percentile_10y, 20.0, 50.0, 85.0, weights["trend"])
    reasons.append(
        f"【趋势通道 {score_trend:.1f}/{weights['trend']:.0f}分】剔除10年复利增长斜率后，当前价格位于对数趋势通道的 **{trend_percentile_10y:.1f}%** 分位"
        f"（相对趋势中轨偏离 **{trend_channel_dev:+.2f}%**；原始绝对价格分位 {raw_percentile_10y:.1f}%）。"
    )

    # ================= 维度 3: 200日均线乖离率 =================
    ma_low, ma_mid, ma_high = (-12.0, 4.0, 22.0) if is_stock else (-8.0, 3.0, 15.0)
    score_ma = calc_smooth_score(ma200_dev, ma_low, ma_mid, ma_high, weights["ma"])
    if ma200_dev > ma_high * 0.8:
        ma_desc = "显著高于200日均线，短期技术面存在超买回调压力"
    elif ma200_dev > 0:
        ma_desc = "运行于200日均线上方，处于稳健多头格局"
    elif ma200_dev > ma_low:
        ma_desc = "紧贴或略低于200日均线，多空力量相对均衡"
    else:
        ma_desc = "大幅低于200日均线，技术面已进入超跌低估区间"
    reasons.append(f"【均线偏离 {score_ma:.1f}/{weights['ma']:.0f}分】相对200日均线乖离率为 **{ma200_dev:+.2f}%**，{ma_desc}。")

    # ================= 维度 4: 10年动量溢价与高点回撤修正 =================
    cagr_excess = cagr_10y - cagr_mid
    effective_excess = cagr_excess + (drawdown_from_high * 0.5)
    score_momentum = calc_smooth_score(effective_excess, -5.0, 2.0, 12.0, weights["momentum"])
    reasons.append(
        f"【动量回撤 {score_momentum:.1f}/{weights['momentum']:.0f}分】过去10年复合年化增速 **{cagr_10y:.2f}%**（基准 {cagr_mid:.1f}%），"
        f"当前距10年最高点回撤 **{drawdown_from_high:.2f}%**。"
    )

    total_score = int(round(score_pe + score_trend + score_ma + score_momentum))
    total_score = max(0, min(100, total_score))

    # --- 结合 VIX 恐慌指数生成择时与仓位建议 ---
    vix_note = ""
    if vix_level is not None:
        if vix_level >= 28.0 and total_score < 55:
            vix_note = f" 【⚡ VIX恐慌共振信号】当前 VIX 飙升至 {vix_level:.2f}（市场极度恐慌），配合当前合理/低估位置，往往对应中长线“黄金坑”左侧分批建仓窗口。"
        elif vix_level <= 13.5 and total_score >= 60:
            vix_note = f" 【⚠️ VIX低波预警】当前 VIX 仅 {vix_level:.2f}（市场极度自满），且估值已偏高，需警惕波动率突然放大引发的快速回撤。"
        else:
            vix_note = f" （当前 VIX 恐慌指数为 {vix_level:.2f}，市场情绪处于常态区间。）"

    if total_score >= 75:
        verdict = "🔴 显著高估 (Overvalued)"
        suggestion = f"当前{target_label}综合估值处于高位区域，建议控制仓位、防范均值回归风险，可采取分批止盈或逢高减持防御策略。{vix_note}"
    elif total_score >= 60:
        verdict = "🟠 合理偏高 (Moderately Overvalued)"
        suggestion = f"{target_label}处于偏强周期但安全边际收窄，建议持有底仓、避免高杠杆追涨，等待回调至均线或趋势中轨附近再行加仓。{vix_note}"
    elif total_score >= 40:
        verdict = "🟡 估值合理 (Fairly Valued)"
        suggestion = f"{target_label}当前基本面与长期增长趋势匹配度良好，适合按既定资产配置比例正常持有或分批定投。{vix_note}"
    else:
        verdict = "🟢 明显低估 (Undervalued)"
        suggestion = f"{target_label}处于历史估值洼地或超跌区间，安全边际充足，适合逆向布局、分批加大配置。{vix_note}"

    return {
        "status": "正常",
        "symbol": symbol,
        "index_name": index_name,
        "is_stock": is_stock,
        "proxy_etf": proxy_etf,
        "base_pe_mid": base_pe_mid,
        "pe_mid": pe_mid,
        "tnx_yield": tnx_yield,
        "vix_level": vix_level,
        "cagr_mid": cagr_mid,
        "weights": weights,
        "sub_scores": {
            "pe": round(score_pe, 1),
            "trend": round(score_trend, 1),
            "ma": round(score_ma, 1),
            "momentum": round(score_momentum, 1)
        },
        "trading_days": len(close_series),
        "start_date": close_series.index[0].strftime("%Y-%m-%d"),
        "end_date": close_series.index[-1].strftime("%Y-%m-%d"),
        "current_price": current_price,
        "high_10y": high_10y,
        "low_10y": low_10y,
        "median_10y": median_10y,
        "drawdown_from_high": drawdown_from_high,
        "percentile_10y": raw_percentile_10y,
        "trend_percentile_10y": trend_percentile_10y,
        "trend_channel_dev": trend_channel_dev,
        "ma200": ma200,
        "ma200_dev": ma200_dev,
        "ma1000": ma1000,
        "ma1000_dev": ma1000_dev,
        "cagr_10y": cagr_10y,
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "effective_pe": effective_pe,
        "peg_ratio": peg_ratio,
        "score": total_score,
        "verdict": verdict,
        "reasons": reasons,
        "suggestion": suggestion
    }


def save_to_markdown(
    market_data_list: list,
    analysis_list: Optional[list] = None,
    filename: Optional[str] = None
):
    """
    将美股大盘行情、宏观基准、多标的 10 年多因子估值诊断、趋势通道图表及近期 K 线保存为 Markdown 报告
    """
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    if filename is None:
        filename = f"us_market_report_{now.strftime('%Y%m%d_%H%M%S')}.md"

    md_lines = [
        f"# 📈 美股大盘行情与宏观多因子估值分析报告",
        f"",
        f"- **生成时间**: `{now_str}`",
        f"- **数据来源**: Yahoo Finance",
        f"- **估值模型**: 宏观利率动态锚定 + 远期PE/PEG混合 + 10年对数趋势通道分位 + 均线乖离与峰值回撤修正",
        f"",
        f"## 1. 核心大盘指数与宏观风向标概览",
        f"",
        f"| 指标 / 指数名称 | 代码 | 最新点位 | 涨跌额 | 涨跌幅 | 开盘价 | 最高价 | 最低价 | 数据日期 |",
        f"| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    ]

    for data in market_data_list:
        if data["status"] == "正常":
            sign = "+" if data["change"] >= 0 else ""
            trend_icon = "🟢" if data["change"] >= 0 else "🔴"
            change_str = f"{sign}{data['change']:.2f}"
            pct_str = f"{trend_icon} {sign}{data['change_pct']:.2f}%"

            row = (
                f"| {data['name']} | `{data['symbol']}` | **{data['price']:,.2f}** | "
                f"{change_str} | {pct_str} | {data['open']:,.2f} | "
                f"{data['high']:,.2f} | {data['low']:,.2f} | {data['date']} |"
            )
            md_lines.append(row)
        else:
            md_lines.append(
                f"| {data['name']} | `{data['symbol']}` | N/A | N/A | N/A | N/A | N/A | N/A | {data['status']} |"
            )

    if analysis_list:
        section_num = 2
        for item in analysis_list:
            symbol, hist_df, valuation, chart_file = item
            index_name = valuation.get("index_name") if valuation else get_display_name(symbol)

            if valuation and valuation.get("status") == "正常":
                proxy_etf = valuation.get("proxy_etf", symbol)
                is_stock = valuation.get("is_stock", False)
                pe_mid = valuation.get("pe_mid", 21.0)
                base_pe_mid = valuation.get("base_pe_mid", pe_mid)
                cagr_mid = valuation.get("cagr_mid", 10.0)
                w = valuation["weights"]
                sub = valuation["sub_scores"]

                pe_col_name = f"市盈率 ({symbol}自身)" if is_stock else f"市盈率 ({proxy_etf}代理)"
                pe_display = f"滚动 {valuation['trailing_pe']:.2f}x" if valuation.get("trailing_pe") else f"暂缺 ({proxy_etf})"
                if valuation.get("forward_pe"):
                    pe_display += f" / 远期 {valuation['forward_pe']:.2f}x"
                if is_stock and valuation.get("peg_ratio"):
                    pe_display += f" (PEG {valuation['peg_ratio']:.2f})"

                model_type = (
                    "个股成长型权重 (PE/PEG 40% / 趋势 20% / 均线 25% / 动量 15%)"
                    if is_stock else
                    "指数均衡型权重 (PE 35% / 趋势 25% / 均线 25% / 动量 15%)"
                )

                pe_ref_note = (
                    f"动态中枢 {pe_mid:.1f}x (基准 {base_pe_mid:.0f}x)"
                    if valuation.get("tnx_yield") is not None else
                    f"历史参考中枢约 {pe_mid:.0f} 倍"
                )

                md_lines.extend([
                    f"",
                    f"## {section_num}. {index_name} (`{symbol}`) 过去10年多因子估值诊断",
                    f"",
                    f"- **统计区间**: `{valuation['start_date']}` 至 `{valuation['end_date']}` (共 **{valuation['trading_days']}** 个交易日)",
                    f"- **适用权重体系**: {model_type}",
                    f"- **综合估值评分**: **{valuation['score']} / 100 分** *(得分越高代表越偏高估；分项：{sub['pe']} + {sub['trend']} + {sub['ma']} + {sub['momentum']})*",
                    f"- **当前市场状态判定**: **{valuation['verdict']}**",
                    f"",
                    f"### 核心量化指标对比表",
                    f"",
                    f"| 评估维度 (权重) | 当前数值 | 10年历史基准 / 动态参考值 | 偏离度 / 分位状态 |",
                    f"| :--- | ---: | ---: | :--- |",
                    f"| **{pe_col_name} ({w['pe']:.0f}%)** | {pe_display} | {pe_ref_note} | 加权PE **{valuation['effective_pe']:.2f}x** ({'高于动态中枢' if valuation.get('effective_pe') and valuation['effective_pe'] > pe_mid else '低于或贴近动态中枢'}) |" if valuation.get("effective_pe") else f"| **{pe_col_name} ({w['pe']:.0f}%)** | 暂缺 | {pe_ref_note} | 权重已动态分配至其余量价因子 |",
                    f"| **对数趋势通道分位 ({w['trend']:.0f}%)** | {valuation['trend_percentile_10y']:.1f}% 分位 | 10年复利增长中轨 (50%分位) | 相对趋势中轨偏离 **{valuation['trend_channel_dev']:+.2f}%** (原始分位 {valuation['percentile_10y']:.1f}%) |",
                    f"| **200日均线乖离 ({w['ma']:.0f}%)** | {valuation['current_price']:,.2f} | MA200: {valuation['ma200']:,.2f} | 乖离率 **{valuation['ma200_dev']:+.2f}%** (MA1000乖离 {valuation['ma1000_dev']:+.2f}%) |",
                    f"| **10年增速与回撤 ({w['momentum']:.0f}%)** | CAGR {valuation['cagr_10y']:.2f}% | 基准增速 ~{cagr_mid:.1f}% / 10年高点 {valuation['high_10y']:,.2f} | 距10年最高点回撤 **{valuation['drawdown_from_high']:.2f}%** |",
                    f"",
                    f"### 因子得分拆解与操作建议",
                ])
                for r in valuation["reasons"]:
                    md_lines.append(f"- {r}")
                md_lines.append(f"- 💡 **策略参考**: {valuation['suggestion']}")

                if chart_file:
                    md_lines.extend([
                        f"",
                        f"### 10年对数趋势通道与历史回撤走势图",
                        f"",
                        f"![{symbol} 10Y Valuation Chart]({chart_file})"
                    ])

                section_num += 1

            if hist_df is not None and not hist_df.empty:
                md_lines.extend([
                    f"",
                    f"### {index_name} (`{symbol}`) 近期日 K 线数据 (最近10个交易日)",
                    f"",
                    f"| 日期 | 开盘价 (Open) | 最高价 (High) | 最低价 (Low) | 收盘价 (Close) | 成交量 (Volume) |",
                    f"| :---: | ---: | ---: | ---: | ---: | ---: |"
                ])

                recent_hist = hist_df.tail(10)
                for idx, row in recent_hist.iterrows():
                    date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)
                    open_val = float(row["Open"])
                    high_val = float(row["High"])
                    low_val = float(row["Low"])
                    close_val = float(row["Close"])
                    vol_val = int(row["Volume"]) if not pd.isna(row["Volume"]) else 0

                    md_lines.append(
                        f"| {date_str} | {open_val:,.2f} | {high_val:,.2f} | {low_val:,.2f} | {close_val:,.2f} | {vol_val:,} |"
                    )

    md_lines.extend([
        f"",
        f"---",
        f"*注：美股常规交易时间为美东时间 09:30 - 16:00。非交易时段显示为最近交易日收盘数据。*"
    ])

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        abs_path = os.path.abspath(filename)
        print(f"✅ 完整分析报告已保存至本地 Markdown 文件: {abs_path}\n")
    except Exception as e:
        print(f"❌ 保存 Markdown 文件失败: {e}\n")


def fetch_and_display_macro_dashboard() -> Tuple[list, Optional[float], Optional[float]]:
    """
    使用多线程并发拉取美股大盘指数及宏观指标（VIX恐慌指数、10年期美债收益率），并在终端打印看板
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 90)
    print(f"📈 美股大盘与宏观风向标并发实时看板  |  本地刷新时间: {now_str}")
    print("=" * 90)
    print(f"{'指数 / 宏观指标':<32} {'代码':<8} {'最新点位':>12} {'涨跌额':>10} {'涨跌幅':>10} {'数据日期':>12}")
    print("-" * 90)

    results_map: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=len(INDICES)) as executor:
        future_to_sym = {
            executor.submit(fetch_index_data, sym, name): sym
            for sym, name in INDICES.items()
        }
        for future in as_completed(future_to_sym):
            sym = future_to_sym[future]
            results_map[sym] = future.result()

    results = []
    vix_level = None
    tnx_yield = None

    for symbol in INDICES.keys():
        data = results_map[symbol]
        results.append(data)

        if data["status"] == "正常":
            if symbol == "^VIX":
                vix_level = data["price"]
            elif symbol == "^TNX":
                tnx_yield = data["price"]

            sign = "+" if data["change"] >= 0 else ""
            change_str = f"{sign}{data['change']:.2f}"
            pct_str = f"{sign}{data['change_pct']:.2f}%"
            print(f"{data['name']:<30} {data['symbol']:<8} {data['price']:>12,.2f} {change_str:>10} {pct_str:>10} {data['date']:>12}")
        else:
            print(f"{data['name']:<30} {data['symbol']:<8} {'N/A':>12} {'N/A':>10} {'N/A':>10} {data['status']}")

    print("=" * 90)
    macro_notes = []
    if tnx_yield is not None:
        macro_notes.append(f"10Y美债收益率: {tnx_yield:.2f}% (已接入动态PE锚定)")
    if vix_level is not None:
        macro_notes.append(f"VIX恐慌指数: {vix_level:.2f} (已接入择时情绪修正)")
    if macro_notes:
        print("🌐 宏观因子状态: " + "  |  ".join(macro_notes) + "\n")
    else:
        print("提示: 美股常规交易时间为美东时间 09:30 - 16:00。\n")

    return results, tnx_yield, vix_level


def parse_cli_args():
    """解析命令行参数，支持直接指定要分析的美股代码与输出选项"""
    parser = argparse.ArgumentParser(
        description="美股大盘行情与宏观多因子动态估值分析系统",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "symbols",
        nargs="*",
        default=["NVDA", "^IXIC", "^GSPC"],
        help="要分析的股票或指数代码列表（空格分隔），例如:\n  python code_artifact.py AAPL MSFT TSLA ^GSPC"
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="不导出 10 年原始日 K 线 CSV 文件"
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="不生成 10 年对数趋势通道 PNG 图表"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="指定生成的 Markdown 报告文件名（默认自动带时间戳命名）"
    )
    args, _ = parser.parse_known_args()
    # 统一转为大写并去重（保持原有顺序）
    seen = set()
    clean_symbols = []
    for s in args.symbols:
        s_up = s.strip().upper()
        if s_up and s_up not in seen:
            seen.add(s_up)
            clean_symbols.append(s_up)
    args.symbols = clean_symbols if clean_symbols else ["NVDA", "^IXIC", "^GSPC"]
    return args


def main():
    """
    主程序入口：并发拉取大盘/宏观行情 -> 并发拉取目标标的10年K线与基本面 -> 动态估值打分与绘图 -> 导出报告
    """
    start_time = time.time()
    args = parse_cli_args()
    target_symbols = args.symbols

    print("正在初始化美股行情与宏观多因子动态估值分析系统...\n")

    # 1. 并发拉取大盘指数与宏观风向标（获取 VIX 与 10Y 美债收益率）
    market_data, tnx_yield, vix_level = fetch_and_display_macro_dashboard()

    # 2. 并发拉取所有目标标的的 10 年日 K 线数据及基本面信息
    print(f"正在并发拉取目标标的 {', '.join(target_symbols)} 的 10 年历史数据与基本面指标...")
    hist_info_map: Dict[str, Tuple[Optional[pd.DataFrame], dict]] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(target_symbols))) as executor:
        future_to_sym = {
            executor.submit(fetch_historical_and_info, sym, "10y", "1d"): sym
            for sym in target_symbols
        }
        for future in as_completed(future_to_sym):
            sym = future_to_sym[future]
            hist_info_map[sym] = future.result()

    # 3. 逐个执行多因子估值建模、标准 CSV 导出与趋势通道可视化
    analysis_results = []
    for sym in target_symbols:
        hist_df_10y, ticker_info = hist_info_map.get(sym, (None, {}))

        if hist_df_10y is not None and not hist_df_10y.empty:
            if not args.no_csv:
                csv_filename = f"{sym.replace('^', '')}_10y_daily_kline.csv"
                hist_df_10y.to_csv(csv_filename)
                print(f"📁 [{sym}] 标准单层表头 10 年日 K 线 CSV 已保存: {os.path.abspath(csv_filename)}")
        else:
            print(f"⚠️ [{sym}] 未能获取到有效的 10 年历史数据，跳过估值分析。")
            continue

        valuation_result = evaluate_market_valuation(
            hist_df_10y,
            symbol=sym,
            ticker_info=ticker_info,
            tnx_yield=tnx_yield,
            vix_level=vix_level
        )

        chart_file = None
        if valuation_result.get("status") == "正常":
            if not args.no_chart:
                chart_file = generate_valuation_chart(hist_df_10y, valuation_result)
                if chart_file:
                    print(f"📊 [{sym}] 10年对数趋势通道图表已生成: {os.path.abspath(chart_file)}")

            sub = valuation_result["sub_scores"]
            idx_name = valuation_result["index_name"]
            print("=" * 90)
            print(f"🔍 {idx_name} ({sym}) 10年多因子估值诊断: {valuation_result['verdict']} (总分: {valuation_result['score']}/100)")
            print(f"   • 得分拆解: 基本面({sub['pe']}) + 趋势通道({sub['trend']}) + 均线乖离({sub['ma']}) + 动量回撤({sub['momentum']})")
            print(f"   • 关键指标: 现价 ${valuation_result['current_price']:,.2f} | 趋势通道分位 {valuation_result['trend_percentile_10y']:.1f}% | MA200偏离 {valuation_result['ma200_dev']:+.2f}% | 高点回撤 {valuation_result['drawdown_from_high']:.2f}%")
            if valuation_result.get("effective_pe"):
                peg_str = f" / PEG {valuation_result['peg_ratio']:.2f}" if valuation_result.get("peg_ratio") else ""
                print(f"   • 动态估值: 加权PE {valuation_result['effective_pe']:.2f}x vs 利率校准中枢 {valuation_result['pe_mid']:.1f}x (滚动PE {valuation_result['trailing_pe'] or 0:.2f}x / 远期PE {valuation_result['forward_pe'] or 0:.2f}x{peg_str})")
            print(f"   • 策略建议: {valuation_result['suggestion']}")
            print("=" * 90 + "\n")

        analysis_results.append((sym, hist_df_10y, valuation_result, chart_file))

    # 4. 导出包含图表的 Markdown 综合报告
    save_to_markdown(market_data, analysis_list=analysis_results, filename=args.output)
    elapsed = time.time() - start_time
    print(f"⏱️ 全流程并发分析完成，总耗时: {elapsed:.2f} 秒。")


if __name__ == "__main__":
    main()