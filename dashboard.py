# =========================================================================
# 📦 [1단계: 필수 패키지 설치 확인 (PDF 변환용 playwright + OS 의존성 포함)]
# =========================================================================
import subprocess
import sys

for pkg in ['finance-datareader', 'yfinance', 'tabulate', 'pandas', 'numpy', 'requests', 'matplotlib', 'playwright']:
    try:
        __import__('FinanceDataReader' if pkg == 'finance-datareader' else pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

# Chromium 바이너리 + 리눅스 공유 라이브러리(libatk-1.0.so.0 등) 일괄 설치
subprocess.run(
    ['playwright', 'install', '--with-deps', 'chromium'],
    check=False,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

import asyncio
import base64
import datetime
import io
import os
import warnings
import FinanceDataReader as fdr
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from IPython.display import HTML, display

warnings.filterwarnings('ignore')

# =========================================================================
# 🔑 [API 인증 키 및 계정 설정 영역]
# =========================================================================
# 한국거래소 Open API 인증키
# 금융감독원 DART API 인증키
# 한국은행 ECOS API 인증키
# 미국 연준 FRED API 인증키
KRX_API_KEY = os.environ.get('KRX_API_KEY', '')
DART_API_KEY = os.environ.get('DART_API_KEY', '')
BOK_ECOS_API_KEY = os.environ.get('BOK_ECOS_API_KEY', '')
FRED_API_KEY = os.environ.get('FRED_API_KEY', '')

# =========================================================================
# ⚙️ [포트폴리오 분석 종목 및 자금시장 설정]
# =========================================================================
TARGET_KR_STOCKS = {
    '005930': '삼성전자',
    '000660': 'SK하이닉스',
    '042700': '한미반도체',
    '035420': 'NAVER',
    '105560': 'KB금융',
}

TARGET_US_STOCKS = ['NVDA', 'AAPL', 'MSFT', 'TSLA', 'GOOGL']

FUND_MARKET_DATA = {
    '고객예탁금(조원)': 54.2,
    '신용융자잔고(조원)': 17.8,
    'MMF잔고(조원)': 195.5,
}

today = datetime.datetime.now()
start_date_yf = (today - datetime.timedelta(days=250)).strftime('%Y-%m-%d')

# =========================================================================
# 📊 [모듈 1] 기술적 지표 및 시그널 판정 함수
# =========================================================================
def calc_technical_indicators(df, close_col='Close', vol_col='Volume'):
    if df is None or len(df) < 30:
        return None
    c = df[close_col].dropna()
    v = df[vol_col].dropna()
    if len(c) < 30:
        return None

    ma20 = c.rolling(20).mean().iloc[-1]
    ma60 = c.rolling(60).mean().iloc[-1] if len(c) >= 60 else ma20
    curr_price = c.iloc[-1]
    prev_price = c.iloc[-2]
    chg_pct = ((curr_price - prev_price) / prev_price) * 100

    alignment = '정배열(강세)' if (curr_price > ma20 > ma60) else ('역배열(약세)' if (curr_price < ma20 < ma60) else '혼조세')
    disparity_20 = ((curr_price / ma20) - 1) * 100

    # RSI (14일)
    delta = c.diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).iloc[-1]
    rsi_val = round(float(rsi), 1) if pd.notna(rsi) else 50.0

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_osc = (macd - signal).iloc[-1]

    # 거래량 비율 (5일 평균 대비)
    vol_ma5 = v.rolling(5).mean().iloc[-2] if len(v) >= 6 else v.mean()
    vol_ratio = (v.iloc[-1] / vol_ma5) * 100 if vol_ma5 > 0 else 0

    support_20d = float(df['Low'].tail(20).min())
    resist_20d = float(df['High'].tail(20).max())

    # 20일 밴드 내 현재가 위치 (%)
    band_pos = ((curr_price - support_20d) / (resist_20d - support_20d) * 100) if resist_20d > support_20d else 50.0
    band_pos = max(0.0, min(100.0, float(band_pos)))

    # AI 퀀트 시그널 자동 판정
    if rsi_val <= 30:
        quant_sig = '🟢 과매도 반등주시'
    elif alignment == '정배열(강세)' and 40 <= rsi_val <= 68 and macd_osc > 0:
        quant_sig = '🔴 추세 매수(Buy)'
    elif rsi_val >= 72:
        quant_sig = '🟠 단기 과열주의'
    elif alignment == '역배열(약세)' and macd_osc < 0:
        quant_sig = '🔵 관망/리스크관리'
    else:
        quant_sig = '⚪ 중립/박스권'

    return {
        '현재가': round(float(curr_price), 2),
        '등락률(%)': round(float(chg_pct), 2),
        '20일선': round(float(ma20), 2),
        '60일선': round(float(ma60), 2),
        '이격도20(%)': round(float(disparity_20), 2),
        '배열상태': alignment,
        'RSI(14)': rsi_val,
        'MACD오실레이터': round(float(macd_osc), 2),
        '거래량비율(5일대비%)': round(float(vol_ratio), 1),
        '20일지지선': round(support_20d, 2),
        '20일저항선': round(resist_20d, 2),
        '밴드위치(%)': round(band_pos, 1),
        '퀀트시그널': quant_sig,
    }

# =========================================================================
# 🌐 [모듈 2] 매크로 & 한·미 시장 지수 수집 (최근 250일 시계열 포함)
# =========================================================================
def get_macro_and_indices():
    macro_tickers = {
        'KOSPI': '^KS11',
        'KOSDAQ': '^KQ11',
        'S&P 500': '^GSPC',
        'NASDAQ': '^IXIC',
        '미 10년물 금리': '^TNX',
        '달러인덱스(DXY)': 'DX-Y.NYB',
        '원/달러 환율': 'KRW=X',
        'VIX(공포지수)': '^VIX',
    }
    rows = []
    history_dict = {}

    for name, ticker in macro_tickers.items():
        try:
            data = yf.Ticker(ticker).history(start=start_date_yf)
            if data is not None and len(data) >= 2:
                close_series = data['Close'].dropna()
                history_dict[name] = close_series
                curr = close_series.iloc[-1]
                prev = close_series.iloc[-2]
                chg = ((curr - prev) / prev) * 100
                rows.append({
                    '지표명': name,
                    '현재치': round(float(curr), 2),
                    '전일대비(%)': round(float(chg), 2),
                })
        except Exception:
            pass

    return pd.DataFrame(rows), history_dict

# =========================================================================
# 📈 [모듈 2-1] 최근 250일 글로벌 매크로/지수 개별 차트 리스트 생성
# =========================================================================
def generate_macro_250d_charts(history_dict):
    chart_specs = [
        ('KOSPI', 'KOSPI Index', '#f87171'),
        ('S&P 500', 'S&P 500 Index', '#60a5fa'),
        ('NASDAQ', 'NASDAQ Composite', '#34d399'),
        ('미 10년물 금리', 'US 10Y Treasury Yield (%)', '#fbbf24'),
        ('달러인덱스(DXY)', 'US Dollar Index (DXY)', '#a78bfa'),
        ('원/달러 환율', 'USD/KRW Exchange Rate', '#f472b6'),
        ('VIX(공포지수)', 'CBOE VIX Fear Index', '#fb923c'),
    ]

    chart_items = []

    for kr_key, title_en, line_color in chart_specs:
        fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor='#1f2937')
        ax.set_facecolor('#1f2937')

        if kr_key in history_dict and not history_dict[kr_key].empty:
            s = history_dict[kr_key].copy()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            ma20 = s.rolling(20).mean()

            ax.plot(s.index, s.values, color=line_color, linewidth=2.0, label='Close')
            ax.plot(s.index, ma20.values, color='#9ca3af', linewidth=1.1, linestyle='--', alpha=0.85, label='20D MA')
            ax.fill_between(s.index, s.values, s.min(), color=line_color, alpha=0.12)

            curr_val = s.iloc[-1]
            min_val = s.min()
            max_val = s.max()
            chg_250d = ((curr_val - s.iloc[0]) / s.iloc[0]) * 100

            ax.set_title(
                f"{kr_key} ({title_en})\nNow: {curr_val:,.2f} ({chg_250d:+.1f}%)  |  H: {max_val:,.2f} / L: {min_val:,.2f}",
                color='#f9fafb', fontsize=10.5, fontweight='bold', loc='left', pad=10
            )
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.legend(loc='upper left', frameon=False, fontsize=8.5, labelcolor='#d1d5db')
        else:
            ax.text(0.5, 0.5, f'No Data ({title_en})', color='#9ca3af', ha='center', va='center')

        ax.tick_params(colors='#9ca3af', labelsize=8.5)
        ax.grid(True, color='#374151', linestyle=':', linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#374151')

        plt.tight_layout(pad=1.2)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=140, facecolor='#1f2937', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        b64_str = base64.b64encode(buf.read()).decode('utf-8')
        chart_items.append((kr_key, b64_str))

    return chart_items

# =========================================================================
# 🇰🇷 [모듈 3] 한국 종목 수급(모바일 API) + 밸류 + 기술적 수집
# =========================================================================
def fetch_naver_mobile_api(code):
    per, pbr, frgn_5d, inst_5d = 'N/A', 'N/A', 'N/A', 'N/A'
    headers = {'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X)'}

    try:
        url_trend = f'https://m.stock.naver.com/api/stock/{code}/trend'
        res = requests.get(url_trend, headers=headers, timeout=5)
        if res.status_code == 200:
            items = res.json()[:5]
            f_sum, i_sum = 0, 0
            for item in items:
                f_val = str(item.get('foreignerPureBuyQuant', '0')).replace(',', '').replace('+', '')
                i_val = str(item.get('organPureBuyQuant', '0')).replace(',', '').replace('+', '')
                f_sum += int(f_val) if f_val.lstrip('-').isdigit() else 0
                i_sum += int(i_val) if i_val.lstrip('-').isdigit() else 0
            frgn_5d = f'{f_sum:+,}주'
            inst_5d = f'{i_sum:+,}주'
    except Exception:
        pass

    try:
        url_int = f'https://m.stock.naver.com/api/stock/{code}/integration'
        res2 = requests.get(url_int, headers=headers, timeout=5)
        if res2.status_code == 200:
            infos = res2.json().get('totalInfos', [])
            for info in infos:
                c_key = info.get('code')
                if c_key == 'per':
                    per = info.get('value', 'N/A')
                elif c_key == 'pbr':
                    pbr = info.get('value', 'N/A')
    except Exception:
        pass

    return per, pbr, frgn_5d, inst_5d

def get_kr_stock_analysis(target_dict):
    rows = []
    for code, name in target_dict.items():
        try:
            df_price = fdr.DataReader(code, start_date_yf)
            if df_price is None or df_price.empty:
                df_price = yf.Ticker(f'{code}.KS').history(period='1y')
            tech = calc_technical_indicators(df_price)
            if tech is None:
                continue
            per, pbr, frgn_5d, inst_5d = fetch_naver_mobile_api(code)
            rows.append({
                '종목명': name,
                '종목코드': code,
                '현재가(원)': f"{int(tech['현재가']):,}",
                '등락률(%)': tech['등락률(%)'],
                '외인5일순매수': frgn_5d,
                '기관5일순매수': inst_5d,
                'PER': per,
                'PBR': pbr,
                '배열상태': tech['배열상태'],
                '20일이격(%)': tech['이격도20(%)'],
                'RSI(14)': tech['RSI(14)'],
                'MACD오실': tech['MACD오실레이터'],
                '거래량비율(%)': tech['거래량비율(5일대비%)'],
                '단기지지/저항(원)': f"{int(tech['20일지지선']):,} / {int(tech['20일저항선']):,}",
                '밴드위치(%)': tech['밴드위치(%)'],
                '퀀트시그널': tech['퀀트시그널'],
            })
        except Exception as e:
            print(f'[한국종목 오류] {name}: {e}')
    return pd.DataFrame(rows)

# =========================================================================
# 🇺🇸 [모듈 4] 미국 주요 종목 실적 + 기술적 수집
# =========================================================================
def get_us_stock_analysis(ticker_list):
    rows = []
    for t in ticker_list:
        try:
            tk = yf.Ticker(t)
            df_price = tk.history(period='1y')
            tech = calc_technical_indicators(df_price)
            if tech is None:
                continue
            info = tk.info
            fwd_pe = info.get('forwardPE', np.nan)
            rev_growth = info.get('revenueGrowth', np.nan)
            earn_growth = info.get('earningsGrowth', np.nan)
            rows.append({
                '티커': t,
                '현재가($)': tech['현재가'],
                '등락률(%)': tech['등락률(%)'],
                'Fwd_PER': round(fwd_pe, 2) if pd.notna(fwd_pe) else 'N/A',
                '매출성장률(%)': round(rev_growth * 100, 1) if pd.notna(rev_growth) else 'N/A',
                '이익성장률(%)': round(earn_growth * 100, 1) if pd.notna(earn_growth) else 'N/A',
                '배열상태': tech['배열상태'],
                '20일이격(%)': tech['이격도20(%)'],
                'RSI(14)': tech['RSI(14)'],
                'MACD오실': tech['MACD오실레이터'],
                '거래량비율(%)': tech['거래량비율(5일대비%)'],
                '단기지지/저항($)': f"{tech['20일지지선']} / {tech['20일저항선']}",
                '밴드위치(%)': tech['밴드위치(%)'],
                '퀀트시그널': tech['퀀트시그널'],
            })
        except Exception as e:
            print(f'[미국종목 오류] {t}: {e}')
    return pd.DataFrame(rows)

# =========================================================================
# 🖥️ [모듈 5] 매크로 카드 클릭 → 차트 이동 & 차트에서 맨 위로 이동 HTML 생성
# =========================================================================
def build_dashboard_html(df_macro, fund_data, credit_ratio, df_kr, df_us, chart_items):
    vix_val = 20.0
    if not df_macro.empty and 'VIX(공포지수)' in df_macro['지표명'].values:
        vix_val = float(df_macro.loc[df_macro['지표명'] == 'VIX(공포지수)', '현재치'].values[0])

    if vix_val >= 23 or credit_ratio >= 35:
        regime_badge = '<span class="regime-badge" style="background:#ef4444;">🚨 RISK-OFF (위험회피 / 현금확대)</span>'
    elif vix_val <= 16:
        regime_badge = '<span class="regime-badge" style="background:#10b981;">🚀 RISK-ON (적극 매수 우위)</span>'
    else:
        regime_badge = '<span class="regime-badge" style="background:#f59e0b;">⚖️ NEUTRAL (중립 / 종목장세)</span>'

    def fmt_chg(val):
        try:
            v = float(val)
            if v > 0:
                return f'<span style="color:#ff4d4f;font-weight:700;">▲ +{v:.2f}%</span>'
            elif v < 0:
                return f'<span style="color:#40a9ff;font-weight:700;">▼ {v:.2f}%</span>'
            return f'<span style="color:#9ca3af;">0.00%</span>'
        except Exception:
            return str(val)

    def fmt_rsi_bar(rsi_val):
        try:
            r = float(rsi_val)
            color = '#10b981' if r <= 30 else ('#f59e0b' if r >= 70 else '#6366f1')
            label = '과매도' if r <= 30 else ('과열' if r >= 70 else '중립')
            return f"""
            <div style="display:flex;align-items:center;gap:5px;">
                <span style="font-weight:700;color:{color};min-width:30px;">{r:.1f}</span>
                <div style="flex:1;background:#374151;height:6px;border-radius:4px;overflow:hidden;min-width:45px;">
                    <div style="width:{min(100, max(0, r))}%;background:{color};height:100%;"></div>
                </div>
                <span style="font-size:10px;color:#9ca3af;">{label}</span>
            </div>"""
        except Exception:
            return str(rsi_val)

    def fmt_band_bar(pos_val, sr_text):
        try:
            p = float(pos_val)
            return f"""
            <div style="font-size:11px;color:#d1d5db;margin-bottom:3px;white-space:nowrap;">{sr_text}</div>
            <div style="background:#374151;height:5px;border-radius:3px;position:relative;width:100%;">
                <div style="width:{p}%;background:linear-gradient(90deg, #3b82f6, #ec4899);height:100%;border-radius:3px;"></div>
            </div>"""
        except Exception:
            return sr_text

    # 차트 키 매핑 (공백/특수문자 안전한 slug 변환)
    def to_slug(label):
        mapping = {
            'KOSPI': 'chart-kospi',
            'S&P 500': 'chart-sp500',
            'NASDAQ': 'chart-nasdaq',
            '미 10년물 금리': 'chart-us10y',
            '달러인덱스(DXY)': 'chart-dxy',
            '원/달러 환율': 'chart-usdkrw',
            'VIX(공포지수)': 'chart-vix',
        }
        return mapping.get(label, 'chart-section')

    available_chart_names = {name for name, _ in chart_items}

    # 1) 매크로 카드 생성 (클릭 시 해당 차트 카드로 부드럽게 이동)
    macro_cards_html = ''
    for _, r in df_macro.iterrows():
        metric_name = r['지표명']
        has_chart = metric_name in available_chart_names
        target_id = to_slug(metric_name) if has_chart else 'chart-section'
        hint_badge = '<span class="card-jump-badge">차트 보기 ↓</span>' if has_chart else '<span class="card-jump-badge muted">차트 영역 ↓</span>'
        macro_cards_html += f"""
        <div class="macro-card clickable-card" onclick="jumpToChart('{target_id}')" role="button" tabindex="0" title="{metric_name} 차트로 이동">
            <div class="macro-top-row">
                <span class="macro-title">{metric_name}</span>
                {hint_badge}
            </div>
            <div class="macro-val">{r['현재치']:,}</div>
            <div class="macro-chg">{fmt_chg(r['전일대비(%)'])}</div>
        </div>"""

    # 2) 한국 종목 테이블 행 생성 (첫 번째 열 sticky 고정)
    kr_rows_html = ''
    for _, r in df_kr.iterrows():
        f_color = '#ff4d4f' if '+' in str(r['외인5일순매수']) else ('#40a9ff' if '-' in str(r['외인5일순매수']) else '#d1d5db')
        i_color = '#ff4d4f' if '+' in str(r['기관5일순매수']) else ('#40a9ff' if '-' in str(r['기관5일순매수']) else '#d1d5db')
        kr_rows_html += f"""
        <tr>
            <td class="sticky-col">
                <div style="font-weight:700;color:#f3f4f6;">{r['종목명']}</div>
                <div style="font-size:10px;color:#9ca3af;">{r['종목코드']}</div>
            </td>
            <td style="text-align:right;font-weight:700;color:#fff;white-space:nowrap;">{r['현재가(원)']}</td>
            <td style="text-align:right;white-space:nowrap;">{fmt_chg(r['등락률(%)'])}</td>
            <td style="text-align:right;color:{f_color};font-size:12px;white-space:nowrap;">{r['외인5일순매수']}</td>
            <td style="text-align:right;color:{i_color};font-size:12px;white-space:nowrap;">{r['기관5일순매수']}</td>
            <td style="text-align:center;color:#d1d5db;font-size:12px;white-space:nowrap;">{r['PER']} / {r['PBR']}</td>
            <td style="text-align:center;font-size:12px;white-space:nowrap;">{r['배열상태']}<br><span style="color:#9ca3af;font-size:11px;">(이격 {r['20일이격(%)']}%)</span></td>
            <td style="min-width:120px;">{fmt_rsi_bar(r['RSI(14)'])}</td>
            <td style="min-width:135px;">{fmt_band_bar(r['밴드위치(%)'], r['단기지지/저항(원)'])}</td>
            <td style="text-align:center;font-weight:700;font-size:12px;white-space:nowrap;">{r['퀀트시그널']}</td>
        </tr>"""

    # 3) 미국 종목 테이블 행 생성 (첫 번째 열 sticky 고정)
    us_rows_html = ''
    for _, r in df_us.iterrows():
        us_rows_html += f"""
        <tr>
            <td class="sticky-col" style="font-weight:800;color:#60a5fa;">{r['티커']}</td>
            <td style="text-align:right;font-weight:700;color:#fff;white-space:nowrap;">${r['현재가($)']}</td>
            <td style="text-align:right;white-space:nowrap;">{fmt_chg(r['등락률(%)'])}</td>
            <td style="text-align:center;color:#d1d5db;white-space:nowrap;">{r['Fwd_PER']}배</td>
            <td style="text-align:right;color:#d1d5db;font-size:12px;white-space:nowrap;">매출 {r['매출성장률(%)']}%<br>이익 {r['이익성장률(%)']}%</td>
            <td style="text-align:center;font-size:12px;white-space:nowrap;">{r['배열상태']}<br><span style="color:#9ca3af;font-size:11px;">(이격 {r['20일이격(%)']}%)</span></td>
            <td style="min-width:120px;">{fmt_rsi_bar(r['RSI(14)'])}</td>
            <td style="text-align:right;font-size:12px;color:#d1d5db;white-space:nowrap;">{r['MACD오실']}<br><span style="color:#9ca3af;font-size:11px;">거래량 {r['거래량비율(%)']}%</span></td>
            <td style="min-width:130px;">{fmt_band_bar(r['밴드위치(%)'], r['단기지지/저항($)'])}</td>
            <td style="text-align:center;font-weight:700;font-size:12px;white-space:nowrap;">{r['퀀트시그널']}</td>
        </tr>"""

    # 4) 개별 차트 카드 생성 (각 카드에 id 및 '맨 위로' 이동 버튼 포함)
    chart_cards_html = ''
    for chart_name, b64_img in chart_items:
        card_id = to_slug(chart_name)
        chart_cards_html += f"""
        <div id="{card_id}" class="chart-card">
            <div class="chart-card-header">
                <span class="chart-card-label">📊 {chart_name}</span>
                <button type="button" class="top-btn" onclick="scrollToTopDashboard()">↑ 맨 위로</button>
            </div>
            <img src="data:image/png;base64,{b64_img}" class="chart-img" alt="{chart_name} 250일 추이 차트" />
        </div>"""

    credit_bar_color = '#ef4444' if credit_ratio >= 35 else ('#f59e0b' if credit_ratio >= 30 else '#10b981')

    dashboard_body = f"""
    <style>
        html {{ scroll-behavior: smooth; }}
        .dash-container {{
            background: #111827;
            color: #f3f4f6;
            font-family: 'Pretendard','Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif;
            padding: 24px;
            border-radius: 12px;
            border: 1px solid #374151;
            max-width: 1280px;
            margin: 10px auto;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            box-sizing: border-box;
        }}
        .dash-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid #374151;
            padding-bottom: 16px;
            margin-bottom: 20px;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .dash-title {{ font-size: 22px; font-weight: 800; color: #ffffff; margin-top: 2px; }}
        .regime-badge {{ color: #fff; padding: 5px 12px; border-radius: 6px; font-weight: 700; display: inline-block; font-size: 13px; }}
        .sec-title {{ font-size: 14px; font-weight: 700; color: #93c5fd; margin-bottom: 10px; }}
        .macro-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-bottom: 22px;
        }}
        .macro-card {{
            background: #1f2937;
            border: 1px solid #374151;
            border-radius: 8px;
            padding: 12px 14px;
            transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
        }}
        .clickable-card {{ cursor: pointer; }}
        .clickable-card:hover {{
            border-color: #60a5fa;
            background: #243247;
            transform: translateY(-2px);
        }}
        .clickable-card:active {{ transform: scale(0.98); }}
        .macro-top-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 6px;
            margin-bottom: 4px;
        }}
        .macro-title {{ font-size: 11px; color: #9ca3af; }}
        .card-jump-badge {{
            font-size: 10px;
            color: #93c5fd;
            background: rgba(59, 130, 246, 0.18);
            padding: 2px 6px;
            border-radius: 4px;
            white-space: nowrap;
            font-weight: 600;
        }}
        .card-jump-badge.muted {{
            color: #9ca3af;
            background: rgba(156, 163, 175, 0.14);
        }}
        .macro-val {{ font-size: 18px; font-weight: 800; color: #f9fafb; margin-bottom: 2px; }}
        .macro-chg {{ font-size: 12px; }}
        .fund-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 12px;
            margin-bottom: 24px;
            background: #1f2937;
            padding: 14px;
            border-radius: 8px;
            border: 1px solid #374151;
        }}
        .scroll-hint {{
            display: none;
            font-size: 11px;
            color: #93c5fd;
            background: #1e293b;
            padding: 5px 10px;
            border-radius: 6px;
            margin-bottom: 6px;
            text-align: center;
        }}
        .table-wrap {{
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
            margin-bottom: 24px;
            border-radius: 8px;
            border: 1px solid #374151;
        }}
        .quant-table {{
            width: 100%;
            border-collapse: collapse;
            background: #1f2937;
            font-size: 13px;
        }}
        .quant-table th {{
            background: #374151;
            color: #e5e7eb;
            padding: 10px;
            font-size: 12px;
            white-space: nowrap;
        }}
        .quant-table td {{
            padding: 10px;
            border-bottom: 1px solid #2d3748;
        }}
        .sticky-col {{
            position: sticky;
            left: 0;
            z-index: 2;
            background: #1f2937;
            border-right: 1px solid #374151;
            white-space: nowrap;
        }}
        .quant-table th.sticky-col {{
            background: #374151;
            z-index: 3;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 14px;
        }}
        .chart-card {{
            background: #1f2937;
            border: 1px solid #374151;
            border-radius: 10px;
            padding: 10px;
            overflow: hidden;
            scroll-margin-top: 14px;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        .chart-card.highlight-chart {{
            border-color: #60a5fa;
            box-shadow: 0 0 0 2px rgba(96, 165, 250, 0.35);
        }}
        .chart-card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            gap: 8px;
        }}
        .chart-card-label {{
            font-size: 13px;
            font-weight: 700;
            color: #e5e7eb;
        }}
        .top-btn {{
            background: #374151;
            color: #f9fafb;
            border: 1px solid #4b5563;
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 11.5px;
            font-weight: 700;
            cursor: pointer;
            white-space: nowrap;
        }}
        .top-btn:hover {{
            background: #2563eb;
            border-color: #3b82f6;
            color: #ffffff;
        }}
        .chart-img {{
            width: 100%;
            height: auto;
            display: block;
            border-radius: 6px;
        }}

        /* 📱 스마트폰(640px 이하) 전용 UX 최적화 */
        @media (max-width: 640px) {{
            .dash-container {{ padding: 12px; margin: 0; border-radius: 0; border-left: none; border-right: none; }}
            .dash-title {{ font-size: 17px; line-height: 1.35; }}
            .regime-badge {{ font-size: 11.5px; padding: 4px 9px; }}
            .macro-grid {{ grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 16px; }}
            .macro-card {{ padding: 9px 10px; }}
            .macro-val {{ font-size: 15px; }}
            .fund-grid {{ grid-template-columns: repeat(2, 1fr); gap: 10px; padding: 10px; margin-bottom: 18px; }}
            .scroll-hint {{ display: block; }}
            .quant-table {{ font-size: 12px; }}
            .quant-table th, .quant-table td {{ padding: 8px 7px; }}
            .chart-grid {{ grid-template-columns: 1fr; gap: 12px; }}
            .chart-card {{ padding: 8px; }}
            .top-btn {{ padding: 6px 10px; font-size: 12px; }}
        }}
    </style>

    <div id="dashboard-top" class="dash-container">
        <!-- 상단 헤더 -->
        <div class="dash-header">
            <div>
                <div style="font-size:11px;color:#60a5fa;font-weight:700;letter-spacing:1px;">AI QUANT & RESEARCH TERMINAL</div>
                <div class="dash-title">📊 글로벌 매크로 · 자금시장 · 종목 통합 대시보드</div>
            </div>
            <div>
                {regime_badge}
                <div style="font-size:11px;color:#9ca3af;margin-top:5px;">업데이트: {today.strftime('%Y-%m-%d %H:%M')}</div>
            </div>
        </div>

        <!-- 섹션 1: 글로벌 매크로 그리드 -->
        <div class="sec-title">🌐 1. 글로벌 매크로 및 양대 시장 지수 (지표 클릭 시 해당 차트로 이동)</div>
        <div class="macro-grid">
            {macro_cards_html}
        </div>

        <!-- 섹션 2: 국내 자금시장 및 레버리지 게이지 -->
        <div class="sec-title">💰 2. 국내 자금시장 유동성 및 신용 레버리지 모니터</div>
        <div class="fund-grid">
            <div>
                <div style="font-size:11px;color:#9ca3af;">증시 대기 자금 (고객예탁금)</div>
                <div style="font-size:17px;font-weight:800;color:#fff;">{fund_data['고객예탁금(조원)']} <span style="font-size:12px;font-weight:400;">조원</span></div>
            </div>
            <div>
                <div style="font-size:11px;color:#9ca3af;">레버리지 자금 (신용융자잔고)</div>
                <div style="font-size:17px;font-weight:800;color:#fff;">{fund_data['신용융자잔고(조원)']} <span style="font-size:12px;font-weight:400;">조원</span></div>
            </div>
            <div>
                <div style="font-size:11px;color:#9ca3af;">단기 부동자금 (MMF 잔고)</div>
                <div style="font-size:17px;font-weight:800;color:#fff;">{fund_data['MMF잔고(조원)']} <span style="font-size:12px;font-weight:400;">조원</span></div>
            </div>
            <div>
                <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:4px;">
                    <span style="color:#9ca3af;">신용비율 (과열 35%)</span>
                    <span style="font-weight:800;color:{credit_bar_color};">{credit_ratio}%</span>
                </div>
                <div style="background:#374151;height:8px;border-radius:5px;overflow:hidden;">
                    <div style="width:{min(100, (credit_ratio / 45.0) * 100)}%;background:{credit_bar_color};height:100%;"></div>
                </div>
            </div>
        </div>

        <!-- 섹션 3: 한국 주요 종목 테이블 -->
        <div class="sec-title">🇰🇷 3. 한국 핵심 종목 (KOSPI) 수급 · 밸류 · 기술적 타점</div>
        <div class="scroll-hint">↔ 표를 좌우로 밀면 종목명이 고정된 채 전체 열을 볼 수 있습니다</div>
        <div class="table-wrap">
            <table class="quant-table">
                <thead>
                    <tr>
                        <th class="sticky-col" style="text-align:left;">종목명</th>
                        <th style="text-align:right;">현재가</th>
                        <th style="text-align:right;">등락률</th>
                        <th style="text-align:right;">외인(5일)</th>
                        <th style="text-align:right;">기관(5일)</th>
                        <th>PER / PBR</th>
                        <th>이평선배열(이격)</th>
                        <th>RSI(14) 게이지</th>
                        <th>20일 지지/저항</th>
                        <th>AI 퀀트 시그널</th>
                    </tr>
                </thead>
                <tbody>
                    {kr_rows_html}
                </tbody>
            </table>
        </div>

        <!-- 섹션 4: 미국 주요 종목 테이블 -->
        <div class="sec-title" style="page-break-before:always;">🇺🇸 4. 미국 핵심 종목 (S&P500 / NASDAQ) 실적 · 밸류 · 기술적 타점</div>
        <div class="scroll-hint">↔ 표를 좌우로 밀면 티커가 고정된 채 전체 열을 볼 수 있습니다</div>
        <div class="table-wrap">
            <table class="quant-table">
                <thead>
                    <tr>
                        <th class="sticky-col" style="text-align:left;">티커</th>
                        <th style="text-align:right;">현재가($)</th>
                        <th style="text-align:right;">등락률</th>
                        <th>Fwd PER</th>
                        <th style="text-align:right;">실적성장(YoY)</th>
                        <th>이평선배열(이격)</th>
                        <th>RSI(14) 게이지</th>
                        <th style="text-align:right;">MACD / 거래량</th>
                        <th>20일 지지/저항</th>
                        <th>AI 퀀트 시그널</th>
                    </tr>
                </thead>
                <tbody>
                    {us_rows_html}
                </tbody>
            </table>
        </div>

        <!-- 섹션 5: 최근 250일 글로벌 주요 지수 개별 차트 -->
        <div id="chart-section" class="sec-title" style="scroll-margin-top:14px;">📈 5. 최근 250일 글로벌 주요 지수 · 금리 · 환율 · VIX 개별 차트</div>
        <div class="scroll-hint">↕ 아래로 스크롤하거나 [↑ 맨 위로] 버튼을 눌러 최상단으로 이동하세요</div>
        <div class="chart-grid">
            {chart_cards_html}
        </div>
    </div>

    <script>
        function jumpToChart(targetId) {{
            var el = document.getElementById(targetId);
            if (!el) return;
            el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            document.querySelectorAll('.chart-card.highlight-chart').forEach(function(c) {{
                c.classList.remove('highlight-chart');
            }});
            if (el.classList.contains('chart-card')) {{
                el.classList.add('highlight-chart');
                setTimeout(function() {{
                    el.classList.remove('highlight-chart');
                }}, 1800);
            }}
        }}

        function scrollToTopDashboard() {{
            var topEl = document.getElementById('dashboard-top');
            if (topEl) {{
                topEl.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            }} else {{
                window.scrollTo({{ top: 0, behavior: 'smooth' }});
            }}
        }}
    </script>
    """
    return dashboard_body

# =========================================================================
# 📄 [모듈 5-1] 대시보드 HTML -> 고화질 PDF 변환 및 자동 다운로드 함수
# =========================================================================
async def export_dashboard_to_pdf(dashboard_html, pdf_filename):
    from playwright.async_api import async_playwright

    full_html = f"""<!DOCTYPE html>
    <html lang="ko">
    <head>
        <meta charset="UTF-8">
        <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;700;800&display=swap" rel="stylesheet">
        <style>
            @page {{
                size: A4 landscape;
                margin: 8mm;
            }}
            body {{
                margin: 0;
                padding: 0;
                background-color: #111827;
                font-family: 'Noto Sans KR', sans-serif !important;
                -webkit-print-color-adjust: exact !important;
                print-color-adjust: exact !important;
            }}
        </style>
    </head>
    <body>
        {dashboard_html}
    </body>
    </html>
    """

    async with async_playwright() as p:
        browser = await p.chromium.launch(args=['--no-sandbox', '--disable-dev-shm-usage'])
        page = await browser.new_page(viewport={'width': 1340, 'height': 900})
        await page.set_content(full_html, wait_until='domcontentloaded')
        await page.wait_for_timeout(1000)
        await page.pdf(
            path=pdf_filename,
            format='A4',
            landscape=True,
            print_background=True,
            scale=0.82,
            margin={'top': '8mm', 'right': '8mm', 'bottom': '8mm', 'left': '8mm'},
        )
        await browser.close()

# =========================================================================
# 📝 [모듈 6] 실행, 화면 렌더링, PDF/HTML 저장 및 마크다운 출력
# =========================================================================
print('🔄 데이터를 수집하고 인터랙티브 대시보드를 렌더링 중입니다...')

df_macro, macro_history = get_macro_and_indices()
df_kr = get_kr_stock_analysis(TARGET_KR_STOCKS)
df_us = get_us_stock_analysis(TARGET_US_STOCKS)
chart_items = generate_macro_250d_charts(macro_history)

credit_ratio = round(
    (FUND_MARKET_DATA['신용융자잔고(조원)'] / FUND_MARKET_DATA['고객예탁금(조원)']) * 100, 2
)

# 1. HTML 빌드 및 코랩 화면 출력
dashboard_html = build_dashboard_html(df_macro, FUND_MARKET_DATA, credit_ratio, df_kr, df_us, chart_items)
display(HTML(dashboard_html))

# 2. 스마트폰·GitHub Pages 공유용 독립형 index.html 저장
standalone_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Quant & Research Dashboard ({today.strftime('%Y-%m-%d')})</title>
    <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;700;800&display=swap" rel="stylesheet">
    <style>
        html {{ scroll-behavior: smooth; }}
        body {{
            margin: 0;
            padding: 12px;
            background-color: #0b0f19;
            font-family: 'Noto Sans KR', sans-serif;
        }}
        @media (max-width: 640px) {{
            body {{ padding: 0; }}
        }}
    </style>
</head>
<body>
    {dashboard_html}
</body>
</html>
"""

with open('index.html', 'w', encoding='utf-8') as f:
    f.write(standalone_html)
print('✅ 인터랙티브 공유 파일 생성 완료: index.html')

# 3. PDF 파일 변환 및 자동 다운로드 실행
pdf_filename = f"AI_Research_Dashboard_{today.strftime('%Y%m%d')}.pdf"
print(f'📄 대시보드를 PDF 파일({pdf_filename})로 변환 중입니다...')

try:
    loop = asyncio.get_event_loop()
    if loop.is_running():
        await export_dashboard_to_pdf(dashboard_html, pdf_filename)
    else:
        loop.run_until_complete(export_dashboard_to_pdf(dashboard_html, pdf_filename))
except RuntimeError:
    asyncio.run(export_dashboard_to_pdf(dashboard_html, pdf_filename))
except Exception as pdf_err:
    print(f'⚠️ PDF 변환 중 오류 발생: {pdf_err}')

if os.path.exists(pdf_filename):
    print(f'✅ PDF 생성 완료: {pdf_filename}')
    try:
        from google.colab import files
        files.download('index.html')
        files.download(pdf_filename)
    except ImportError:
        print(f'💡 로컬 환경에서는 현재 작업 폴더에서 [index.html]과 [{pdf_filename}] 파일을 바로 열 수 있습니다.')

# 4. AI(Gemini/Claude) 복사·붙여넣기용 마크다운 파일 저장 및 하단 접기(Collapsible) 제공
md_output = f"""# 📅 데일리 AI 리서치 센터 정량 데이터 팩 ({today.strftime('%Y-%m-%d')})

## 1. 글로벌 매크로 및 양대 시장 지수
{df_macro.to_markdown(index=False) if not df_macro.empty else '데이터 없음'}

## 2. 국내 자금시장 및 레버리지 동향
- **고객예탁금**: {FUND_MARKET_DATA['고객예탁금(조원)']} 조원
- **신용융자잔고**: {FUND_MARKET_DATA['신용융자잔고(조원)']} 조원
- **예탁금 대비 신용잔고 비율**: **{credit_ratio}%**
- **MMF 잔고**: {FUND_MARKET_DATA['MMF잔고(조원)']} 조원

## 3. 한국 주요 종목 (KOSPI) 수급·밸류·기술적 지표
{df_kr.to_markdown(index=False) if not df_kr.empty else '데이터 없음'}

## 4. 미국 주요 종목 (S&P500 / NASDAQ) 실적·밸류·기술적 지표
{df_us.to_markdown(index=False) if not df_us.empty else '데이터 없음'}
"""

with open('daily_ai_research_input.md', 'w', encoding='utf-8') as f:
    f.write(md_output)

display(HTML(f"""
<details style="margin-top:14px;background:#1f2937;color:#e5e7eb;padding:12px 16px;border-radius:8px;border:1px solid #374151;max-width:1280px;margin-left:auto;margin-right:auto;cursor:pointer;">
    <summary style="font-weight:700;color:#60a5fa;">📋 [클릭하여 펼치기] Gemini / Claude 입력용 마크다운(Markdown) 원본 텍스트 복사</summary>
    <pre style="background:#111827;color:#d1d5db;padding:12px;border-radius:6px;overflow-x:auto;font-size:12px;margin-top:10px;">{md_output}</pre>
</details>
"""))
