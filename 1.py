import yfinance as yf
import pandas as pd
from datetime import datetime
import time
import sys
import os

# 定义美股核心大盘指数的 Yahoo Finance 代码及中文名称映射
INDICES = {
    "^GSPC": "标普500指数 (S&P 500)",
    "^DJI":  "道琼斯工业平均指数 (Dow Jones)",
    "^IXIC": "纳斯达克综合指数 (NASDAQ)",
    "^RUT":  "罗素2000指数 (Russell 2000)",
    "^VIX":  "恐慌指数 (CBOE VIX)"
}

def fetch_index_data(symbol: str, name: str) -> dict:
    """
    获取单个指数的最新行情数据
    
    参数:
        symbol (str): Yahoo Finance 股票/指数代码
        name (str): 指数中文名称
    返回:
        dict: 包含最新价、涨跌额、涨跌幅、最高/最低价等信息的字典
    """
    try:
        ticker = yf.Ticker(symbol)
        # 获取最近 5 个交易日的数据，确保即使在周末或节假日也能拿到最新收盘价和前收盘价
        hist = ticker.history(period="5d")
        
        if hist.empty or len(hist) < 2:
            return {
                "name": name,
                "symbol": symbol,
                "status": "数据不足",
                "price": None
            }
        
        # 最新一个交易日的数据
        latest_day = hist.iloc[-1]
        # 上一个交易日的数据（用于计算前收盘价）
        prev_day = hist.iloc[-2]
        
        current_price = float(latest_day['Close'])
        prev_close = float(prev_day['Close'])
        open_price = float(latest_day['Open'])
        high_price = float(latest_day['High'])
        low_price = float(latest_day['Low'])
        volume = int(latest_day['Volume'])
        
        # 计算涨跌额与涨跌幅
        change = current_price - prev_close
        change_pct = (change / prev_close) * 100
        
        # 获取数据对应的时间戳
        data_date = hist.index[-1].strftime('%Y-%m-%d')
        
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
        return {
            "name": name,
            "symbol": symbol,
            "status": f"获取失败: {str(e)}",
            "price": None
        }

def save_to_markdown(market_data_list: list, hist_df: pd.DataFrame = None, filename: str = None):
    """
    将获取到的美股大盘行情和历史数据保存为本地 Markdown (.md) 文件
    
    参数:
        market_data_list (list): 包含各指数行情字典的列表
        hist_df (pd.DataFrame): 历史K线数据 DataFrame (可选)
        filename (str): 保存的文件名，默认按当前日期时间命名
    """
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    
    if filename is None:
        filename = f"us_market_report_{now.strftime('%Y%m%d_%H%M%S')}.md"
        
    md_lines = [
        f"# 📈 美股大盘行情报告",
        f"",
        f"- **生成时间**: `{now_str}`",
        f"- **数据来源**: Yahoo Finance",
        f"",
        f"## 1. 核心大盘指数概览",
        f"",
        f"| 指数名称 | 代码 | 最新点位 | 涨跌额 | 涨跌幅 | 开盘价 | 最高价 | 最低价 | 数据日期 |",
        f"| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    ]
    
    for data in market_data_list:
        if data["status"] == "正常":
            sign = "+" if data["change"] >= 0 else ""
            # 使用 Emoji 直观区分涨跌（美股绿涨红跌）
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
            md_lines.append(f"| {data['name']} | `{data['symbol']}` | N/A | N/A | N/A | N/A | N/A | N/A | {data['status']} |")
            
    # 如果传入了历史 K 线数据，也一并写入 Markdown
    if hist_df is not None and not hist_df.empty:
        md_lines.extend([
            f"",
            f"## 2. 标普500 (^GSPC) 近期历史 K 线数据 (最近5个交易日)",
            f"",
            f"| 日期 | 开盘价 (Open) | 最高价 (High) | 最低价 (Low) | 收盘价 (Close) | 成交量 (Volume) |",
            f"| :---: | ---: | ---: | ---: | ---: | ---: |"
        ])
        
        recent_hist = hist_df.tail(5)
        for idx, row in recent_hist.iterrows():
            date_str = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)
            # 兼容 yfinance 不同版本的单层或多层列名索引
            open_val = float(row['Open'].iloc[0]) if isinstance(row['Open'], pd.Series) else float(row['Open'])
            high_val = float(row['High'].iloc[0]) if isinstance(row['High'], pd.Series) else float(row['High'])
            low_val = float(row['Low'].iloc[0]) if isinstance(row['Low'], pd.Series) else float(row['Low'])
            close_val = float(row['Close'].iloc[0]) if isinstance(row['Close'], pd.Series) else float(row['Close'])
            vol_val = int(row['Volume'].iloc[0]) if isinstance(row['Volume'], pd.Series) else int(row['Volume'])
            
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
        print(f"✅ 行情报告已成功保存至本地 Markdown 文件: {abs_path}\n")
    except Exception as e:
        print(f"❌ 保存 Markdown 文件失败: {e}\n")

def display_market_dashboard() -> list:
    """
    格式化并在终端打印美股大盘行情看板，并返回收集到的数据列表
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 85)
    print(f"📈 美股大盘实时/最新行情看板  |  本地刷新时间: {now_str}")
    print("=" * 85)
    print(f"{'指数名称':<28} {'代码':<8} {'最新点位':>12} {'涨跌额':>10} {'涨跌幅':>10} {'数据日期':>12}")
    print("-" * 85)
    
    results = []
    for symbol, name in INDICES.items():
        data = fetch_index_data(symbol, name)
        results.append(data)
        
        if data["status"] == "正常":
            # 格式化涨跌符号（美股习惯：绿涨红跌，此处用 +/- 号直观表示）
            sign = "+" if data["change"] >= 0 else ""
            change_str = f"{sign}{data['change']:.2f}"
            pct_str = f"{sign}{data['change_pct']:.2f}%"
            
            print(f"{data['name']:<26} {data['symbol']:<8} {data['price']:>12,.2f} {change_str:>10} {pct_str:>10} {data['date']:>12}")
        else:
            print(f"{data['name']:<26} {data['symbol']:<8} {'N/A':>12} {'N/A':>10} {'N/A':>10} {data['status']}")
            
    print("=" * 85)
    print("提示: 美股常规交易时间为美东时间 09:30 - 16:00。非交易时段显示为最近交易日收盘数据。\n")
    return results

    """
    格式化并在终端打印美股大盘行情看板
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 85)
    print(f"📈 美股大盘实时/最新行情看板  |  本地刷新时间: {now_str}")
    print("=" * 85)
    print(f"{'指数名称':<28} {'代码':<8} {'最新点位':>12} {'涨跌额':>10} {'涨跌幅':>10} {'数据日期':>12}")
    print("-" * 85)
    
    for symbol, name in INDICES.items():
        data = fetch_index_data(symbol, name)
        
        if data["status"] == "正常":
            # 格式化涨跌符号（美股习惯：绿涨红跌，此处用 +/- 号直观表示）
            sign = "+" if data["change"] >= 0 else ""
            change_str = f"{sign}{data['change']:.2f}"
            pct_str = f"{sign}{data['change_pct']:.2f}%"
            
            print(f"{data['name']:<26} {data['symbol']:<8} {data['price']:>12,.2f} {change_str:>10} {pct_str:>10} {data['date']:>12}")
        else:
            print(f"{data['name']:<26} {data['symbol']:<8} {'N/A':>12} {'N/A':>10} {'N/A':>10} {data['status']}")
            
    print("=" * 85)
    print("提示: 美股常规交易时间为美东时间 09:30 - 16:00。非交易时段显示为最近交易日收盘数据。\n")

def get_historical_data(symbol: str = "^GSPC", period: str = "1mo", interval: str = "1d"):
    """
    获取指定大盘指数的历史 K 线数据（可用于后续量化分析或绘图）
    
    参数:
        symbol (str): 指数代码，默认标普500 (^GSPC)
        period (str): 时间跨度，如 '1d', '5d', '1mo', '3mo', '1y', 'max'
        interval (str): K线周期，如 '1m', '5m', '1h', '1d', '1wk'
    """
    print(f"正在获取 {INDICES.get(symbol, symbol)} 最近 {period} (周期: {interval}) 的历史数据...")
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if not df.empty:
            print(df.tail(5)) # 打印最近5条记录
            return df
        else:
            print("未获取到历史数据。")
            return None
    except Exception as e:
        print(f"获取历史数据出错: {e}")
        return None

def main():
    """
    主程序入口：支持单次查询并导出 Markdown，或定时循环监控模式
    """
    print("正在初始化美股行情获取程序...")
    
    # 1. 执行大盘行情展示并收集数据
    market_data = display_market_dashboard()
    
    # 2. 获取标普500历史K线数据
    hist_df = get_historical_data(symbol="^GSPC", period="1mo", interval="1d")
    
    # 3. 将大盘行情和历史数据保存到本地 Markdown 文件
    # 默认生成带时间戳的文件（如 us_market_report_20261130_162100.md）
    # 如果希望每次覆盖同一个文件，可传入固定文件名，例如: filename="us_market_latest.md"
    save_to_markdown(market_data, hist_df)
    
    # 4. 可选：开启自动轮询监控模式（默认关闭，取消下方注释即可每60秒自动刷新并保存）
    """
    refresh_interval = 60  # 刷新间隔（秒）
    print(f"\n已开启实时监控模式，每 {refresh_interval} 秒自动刷新一次 (按 Ctrl+C 退出)...")
    try:
        while True:
            time.sleep(refresh_interval)
            latest_data = display_market_dashboard()
            save_to_markdown(latest_data, filename="us_market_latest.md")
    except KeyboardInterrupt:
        print("\n用户手动退出监控程序。")
        sys.exit(0)
    """

if __name__ == "__main__":
    main()