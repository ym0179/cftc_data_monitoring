"""
CFTC COT 이상치 탐지 및 자동 리포트 생성 시스템 v2
- 매주 업데이트되는 CFTC 포지션 데이터 이상치 탐지
- GPT API를 통한 전문적인 주간 리포트 자동 생성
- Colab 환경 최적화
"""

import cot_reports as cot
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import yfinance as yf
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from matplotlib.backends.backend_pdf import PdfPages
import warnings
from datetime import datetime, timedelta
from collections import defaultdict
import os
import json

warnings.filterwarnings('ignore')

# ========================================================================================
# 1. 설정 및 매핑
# ========================================================================================

# 한글 폰트 설정 (Colab 환경)
def setup_korean_font():
    """Colab 환경에서 한글 폰트 설정"""
    try:
        # Colab에서 한글 폰트 설치
        import subprocess
        subprocess.run(['apt-get', 'install', '-y', 'fonts-nanum'],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        font_path = '/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf'
        if os.path.exists(font_path):
            font_prop = fm.FontProperties(fname=font_path)
            fm.fontManager.addfont(font_path)
            plt.rcParams['font.family'] = 'NanumBarunGothic'
            plt.rcParams['axes.unicode_minus'] = False
            print("✓ 한글 폰트 설정 완료")
            return font_prop
    except:
        pass

    # 대체 폰트
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    print("⚠ 기본 폰트 사용 (한글 표시 제한)")
    return None

# 분석할 마켓 리스트 (통화 + 원자재)
MARKETS = [
    # FX - Traders in Financial Futures
    'EURO FX - CHICAGO MERCANTILE EXCHANGE',
    'BRAZILIAN REAL - CHICAGO MERCANTILE EXCHANGE',
    'SWISS FRANC - CHICAGO MERCANTILE EXCHANGE',
    'BRITISH POUND - CHICAGO MERCANTILE EXCHANGE',
    'JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE',
    'CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE',
    'AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE',
    'NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE',
    'MEXICAN PESO - CHICAGO MERCANTILE EXCHANGE',
    'USD INDEX - ICE FUTURES U.S.',

    # Commodities - Disaggregated Futures
    'CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE',
    'GOLD - COMMODITY EXCHANGE INC.',
    'SILVER - COMMODITY EXCHANGE INC.',
    'COPPER-GRADE #1 - COMMODITY EXCHANGE INC.'
]

# 시장 이름 매핑 (간단한 이름)
MARKET_NAMES = {
    # FX
    'EURO FX - CHICAGO MERCANTILE EXCHANGE': 'EUR',
    'BRAZILIAN REAL - CHICAGO MERCANTILE EXCHANGE': 'BRL',
    'SWISS FRANC - CHICAGO MERCANTILE EXCHANGE': 'CHF',
    'BRITISH POUND - CHICAGO MERCANTILE EXCHANGE': 'GBP',
    'JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE': 'JPY',
    'CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE': 'CAD',
    'AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE': 'AUD',
    'NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE': 'NZD',
    'MEXICAN PESO - CHICAGO MERCANTILE EXCHANGE': 'MXN',
    'USD INDEX - ICE FUTURES U.S.': 'USD Index',

    # Commodities
    'CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE': 'WTI',
    'GOLD - COMMODITY EXCHANGE INC.': 'Gold',
    'SILVER - COMMODITY EXCHANGE INC.': 'Silver',
    'COPPER-GRADE #1 - COMMODITY EXCHANGE INC.': 'Copper'
}

# 한글 풀네임 매핑 (리포트용)
MARKET_NAMES_KR = {
    # FX
    'EURO FX - CHICAGO MERCANTILE EXCHANGE': '유로화 (EUR/USD)',
    'BRAZILIAN REAL - CHICAGO MERCANTILE EXCHANGE': '브라질 헤알 (USD/BRL)',
    'SWISS FRANC - CHICAGO MERCANTILE EXCHANGE': '스위스 프랑 (USD/CHF)',
    'BRITISH POUND - CHICAGO MERCANTILE EXCHANGE': '영국 파운드 (GBP/USD)',
    'JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE': '일본 엔 (USD/JPY)',
    'CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE': '캐나다 달러 (USD/CAD)',
    'AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE': '호주 달러 (AUD/USD)',
    'NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE': '뉴질랜드 달러 (NZD/USD)',
    'MEXICAN PESO - CHICAGO MERCANTILE EXCHANGE': '멕시코 페소 (USD/MXN)',
    'USD INDEX - ICE FUTURES U.S.': '달러 인덱스',

    # Commodities
    'CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE': 'WTI 원유',
    'GOLD - COMMODITY EXCHANGE INC.': '금 (Gold)',
    'SILVER - COMMODITY EXCHANGE INC.': '은 (Silver)',
    'COPPER-GRADE #1 - COMMODITY EXCHANGE INC.': '구리 (Copper)'
}

# 구 명칭 매핑 (하위 호환성)
OLD_NAMES = {
    'USD INDEX - ICE FUTURES U.S.': 'U.S. DOLLAR INDEX - ICE FUTURES U.S.',
    'BRITISH POUND - CHICAGO MERCANTILE EXCHANGE': 'BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE',
    'NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE': 'NEW ZEALAND DOLLAR - CHICAGO MERCANTILE EXCHANGE'
}

# 이상치 탐지 방법 설명 (전문가용 간단 버전)
ANOMALY_METHODS = {
    'Z-Score (포지션)': '포지션 규모 극값',
    'Z-Score (변화)': '포지션 변화 급증',
    'Isolation Forest': '비정상 패턴',
    'DBSCAN': '이례적 구조',
    'Position Limits': '과거 극한값 근접'
}

# 일반인용 설명 (리포트용)
ANOMALY_DESCRIPTIONS_SIMPLE = {
    'Z-Score (포지션)': '현재 포지션이 과거 평균 대비 극단적으로 높거나 낮은 수준',
    'Z-Score (변화)': '포지션 변화량이 평소와 비교해 비정상적으로 큰 폭',
    'Isolation Forest': '여러 지표를 종합했을 때 과거 데이터와 크게 다른 이상 패턴',
    'DBSCAN': '포지션의 전반적인 구조가 일반적인 패턴에서 벗어남',
    'Position Limits': '역사적 최고/최저 수준의 90% 이상에 도달한 극단적 포지션'
}

# ========================================================================================
# 2. COT 데이터 로딩
# ========================================================================================

def load_cot_data_all_markets(markets, begin_year=2020, end_year=2025):
    """
    모든 마켓의 COT 데이터 로딩 (TFF + Disaggregated)

    Returns:
        DataFrame: 전체 COT 데이터 (만 계약 단위)
    """
    print(f"📊 COT 데이터 로딩 중... ({begin_year}-{end_year})")
    data = []

    # 1. Traders in Financial Futures (통화)
    print("  → TFF 데이터 (통화)")
    for year in range(begin_year, end_year + 1):
        try:
            single_year = pd.DataFrame(cot.cot_year(year, cot_report_type='traders_in_financial_futures_fut'))
            data.append(single_year)
        except Exception as e:
            print(f"    ⚠ {year}년 TFF 로딩 실패: {e}")

    # 2. Disaggregated (원자재)
    print("  → Disaggregated 데이터 (원자재)")
    for year in range(begin_year, end_year + 1):
        try:
            single_year = pd.DataFrame(cot.cot_year(year, cot_report_type='disaggregated_fut'))
            data.append(single_year)
        except Exception as e:
            print(f"    ⚠ {year}년 Disaggregated 로딩 실패: {e}")

    if not data:
        raise ValueError("COT 데이터 로딩 실패")

    cot_data = pd.concat(data, ignore_index=True)

    # 모든 가능한 이름 리스트
    all_market_names = markets + list(OLD_NAMES.values())

    # 필터링
    filtered_cot = cot_data[cot_data['Market_and_Exchange_Names'].isin(all_market_names)].copy()

    # 구 명칭 → 신 명칭 통일
    for new_name, old_name in OLD_NAMES.items():
        filtered_cot.loc[filtered_cot['Market_and_Exchange_Names'] == old_name, 'Market_and_Exchange_Names'] = new_name

    # 날짜 변환
    filtered_cot['date'] = pd.to_datetime(filtered_cot['As_of_Date_In_Form_YYMMDD'], format="%y%m%d")
    filtered_cot.set_index('date', inplace=True)
    filtered_cot.sort_index(inplace=True)

    # 포지션 계산 (만 계약 단위)
    # TFF (통화)
    if 'Lev_Money_Positions_Long_All' in filtered_cot.columns:
        filtered_cot['Lev Fund Net'] = (
            filtered_cot['Lev_Money_Positions_Long_All'].fillna(0) -
            filtered_cot['Lev_Money_Positions_Short_All'].fillna(0)
        ) / 10000
        filtered_cot['Asset Mgr Net'] = (
            filtered_cot['Asset_Mgr_Positions_Long_All'].fillna(0) -
            filtered_cot['Asset_Mgr_Positions_Short_All'].fillna(0)
        ) / 10000
    else:
        filtered_cot['Lev Fund Net'] = 0
        filtered_cot['Asset Mgr Net'] = 0

    # Disaggregated (원자재) - Managed Money
    if 'M_Money_Positions_Long_All' in filtered_cot.columns:
        managed_money = (
            filtered_cot['M_Money_Positions_Long_All'].fillna(0) -
            filtered_cot['M_Money_Positions_Short_All'].fillna(0)
        ) / 10000
        # 원자재는 Managed Money를 레버리지 펀드로 취급
        filtered_cot['Lev Fund Net'] = filtered_cot['Lev Fund Net'].fillna(0) + managed_money.fillna(0)

    # 전체 순포지션
    filtered_cot['Total Net'] = filtered_cot['Lev Fund Net'].fillna(0) + filtered_cot['Asset Mgr Net'].fillna(0)

    # 포지션 변화
    for col in ['Lev Fund Net', 'Asset Mgr Net', 'Total Net']:
        filtered_cot[f'{col} Change'] = filtered_cot.groupby('Market_and_Exchange_Names')[col].diff()

    print(f"✓ 데이터 로딩 완료: {len(filtered_cot):,}건")

    return filtered_cot

# ========================================================================================
# 3. 이상치 탐지 알고리즘
# ========================================================================================

def detect_zscore_anomalies(series, threshold=3.0, window=52):
    """Z-score 기반 이상치 탐지"""
    rolling_mean = series.rolling(window=window, min_periods=10).mean()
    rolling_std = series.rolling(window=window, min_periods=10).std()
    z_scores = (series - rolling_mean) / rolling_std
    anomalies = abs(z_scores) > threshold
    return anomalies, z_scores

def detect_isolation_forest_anomalies(df, columns=['Lev Fund Net', 'Asset Mgr Net'], contamination=0.05):
    """Isolation Forest 이상치 탐지"""
    X = df[columns].copy()
    X = X.fillna(method='ffill').fillna(method='bfill')

    if len(X) < 10:
        return pd.Series(False, index=df.index)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    anomalies = iso_forest.fit_predict(X_scaled) == -1

    return pd.Series(anomalies, index=df.index)

def detect_dbscan_anomalies(df, columns=['Lev Fund Net', 'Asset Mgr Net'], eps=0.5, min_samples=5):
    """DBSCAN 클러스터링 이상치 탐지"""
    X = df[columns].copy()
    X = X.fillna(method='ffill').fillna(method='bfill')

    if len(X) < min_samples:
        return pd.Series(False, index=df.index)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)

    anomalies = labels == -1
    return pd.Series(anomalies, index=df.index)

def analyze_position_limits(series, critical_threshold=0.9):
    """포지션 한계 분석 (과거 극값의 90% 이상)"""
    max_position = series.max()
    min_position = series.min()

    critical_high = max_position * critical_threshold
    critical_low = min_position * critical_threshold

    criticals = (series >= critical_high) | (series <= critical_low)
    return criticals

def detect_consecutive_anomalies(anomaly_series, min_consecutive=3):
    """
    연속 이상치 탐지

    Args:
        anomaly_series: boolean Series
        min_consecutive: 최소 연속 횟수

    Returns:
        dict: {date: consecutive_count}
    """
    consecutive_dict = {}
    consecutive_count = 0

    for idx, is_anomaly in anomaly_series.items():
        if is_anomaly:
            consecutive_count += 1
            if consecutive_count >= min_consecutive:
                consecutive_dict[idx] = consecutive_count
        else:
            consecutive_count = 0

    return consecutive_dict

def detect_market_anomalies(market_data, market_name, recent_days=30):
    """
    단일 마켓 이상치 탐지

    Returns:
        list: 이상치 정보 딕셔너리 리스트
    """
    if len(market_data) == 0:
        return []

    anomaly_results = {}

    # 1. Z-Score (포지션)
    lev_anom, _ = detect_zscore_anomalies(market_data['Lev Fund Net'])
    asst_anom, _ = detect_zscore_anomalies(market_data['Asset Mgr Net'])
    total_anom, _ = detect_zscore_anomalies(market_data['Total Net'])
    anomaly_results['Z-Score (포지션)'] = lev_anom | asst_anom | total_anom

    # 2. Z-Score (변화)
    lev_anom, _ = detect_zscore_anomalies(market_data['Lev Fund Net Change'])
    asst_anom, _ = detect_zscore_anomalies(market_data['Asset Mgr Net Change'])
    total_anom, _ = detect_zscore_anomalies(market_data['Total Net Change'])
    anomaly_results['Z-Score (변화)'] = lev_anom | asst_anom | total_anom

    # 3. Isolation Forest
    anomaly_results['Isolation Forest'] = detect_isolation_forest_anomalies(market_data)

    # 4. DBSCAN
    anomaly_results['DBSCAN'] = detect_dbscan_anomalies(market_data)

    # 5. Position Limits
    lev_crit = analyze_position_limits(market_data['Lev Fund Net'])
    asst_crit = analyze_position_limits(market_data['Asset Mgr Net'])
    total_crit = analyze_position_limits(market_data['Total Net'])
    anomaly_results['Position Limits'] = lev_crit | asst_crit | total_crit

    # 최근 이상치 필터링
    cutoff_date = market_data.index.max() - pd.DateOffset(days=recent_days)
    recent_data = market_data[market_data.index > cutoff_date]

    recent_anomalies = []

    for method, anomalies in anomaly_results.items():
        recent_method_anomalies = anomalies.loc[recent_data.index]

        if recent_method_anomalies.any():
            # 연속 이상치 체크
            consecutive = detect_consecutive_anomalies(anomalies)

            anomaly_dates = recent_method_anomalies[recent_method_anomalies].index

            for date in anomaly_dates:
                consecutive_count = consecutive.get(date, 1)

                recent_anomalies.append({
                    'market_name': market_name,
                    'date': date,
                    'method': method,
                    'lev_net': market_data.loc[date, 'Lev Fund Net'],
                    'asset_net': market_data.loc[date, 'Asset Mgr Net'],
                    'total_net': market_data.loc[date, 'Total Net'],
                    'lev_change': market_data.loc[date, 'Lev Fund Net Change'],
                    'asset_change': market_data.loc[date, 'Asset Mgr Net Change'],
                    'total_change': market_data.loc[date, 'Total Net Change'],
                    'consecutive_weeks': consecutive_count
                })

    return recent_anomalies

# ========================================================================================
# 4. 데이터 저장 (GPT 입력용)
# ========================================================================================

def save_raw_position_data(cot_data, filename='CFTC_Raw_Position_Data.txt'):
    """
    최신 주간 포지션 데이터를 TXT로 저장 (GPT 입력용)
    """
    latest_date = cot_data.index.max()
    latest_data = cot_data[cot_data.index == latest_date]

    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("CFTC 주간 선물 포지션 데이터 (최신)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"기준일: {latest_date.strftime('%Y년 %m월 %d일')} (화요일 기준)\n")
        f.write(f"업데이트: {datetime.now().strftime('%Y년 %m월 %d일 %H:%M')}\n\n")
        f.write("※ 미국 상품선물거래위원회(CFTC) 주간 선물 포지션 데이터\n")
        f.write("※ 레버리지펀드: CTA, 헤지펀드 등 투기적 거래자\n")
        f.write("※ 자산운용사: 연기금, 보험, 펀드 운용사 등\n")
        f.write("※ 단위: 만 계약\n\n")
        f.write("=" * 80 + "\n\n")

        for market in MARKETS:
            market_latest = latest_data[latest_data['Market_and_Exchange_Names'] == market]

            if len(market_latest) == 0:
                continue

            row = market_latest.iloc[0]
            short_name = MARKET_NAMES[market]
            kr_name = MARKET_NAMES_KR[market]

            f.write(f"[{short_name}] {kr_name}\n")
            f.write("-" * 80 + "\n")
            f.write(f"  레버리지펀드 순포지션: {row['Lev Fund Net']:>10.2f} 만계약")
            if not pd.isna(row['Lev Fund Net Change']):
                f.write(f"  (변화: {row['Lev Fund Net Change']:+.2f})\n")
            else:
                f.write("\n")

            f.write(f"  자산운용사 순포지션:   {row['Asset Mgr Net']:>10.2f} 만계약")
            if not pd.isna(row['Asset Mgr Net Change']):
                f.write(f"  (변화: {row['Asset Mgr Net Change']:+.2f})\n")
            else:
                f.write("\n")

            f.write(f"  전체 순포지션:         {row['Total Net']:>10.2f} 만계약")
            if not pd.isna(row['Total Net Change']):
                f.write(f"  (변화: {row['Total Net Change']:+.2f})\n")
            else:
                f.write("\n")
            f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("End of Raw Position Data\n")

    print(f"✓ Raw 포지션 데이터 저장: {filename}")
    return filename

def save_anomaly_data(anomalies, filename='CFTC_Anomaly_Detection.txt'):
    """
    이상치 탐지 결과를 TXT로 저장 (GPT 입력용)
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("CFTC 포지션 이상치 탐지 결과\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"분석 일시: {datetime.now().strftime('%Y년 %m월 %d일 %H:%M')}\n")
        f.write(f"총 이상치 발견: {len(anomalies)}건\n\n")

        # 이상치 탐지 방법 설명
        f.write("【 이상치 탐지 방법 설명 】\n")
        f.write("-" * 80 + "\n")
        for method, desc in ANOMALY_DESCRIPTIONS_SIMPLE.items():
            f.write(f"• {method}\n")
            f.write(f"  → {desc}\n\n")

        f.write("=" * 80 + "\n\n")

        if len(anomalies) == 0:
            f.write("최근 이상치가 탐지되지 않았습니다.\n")
            f.write("모든 포지션이 정상 범위 내에 있습니다.\n")
        else:
            # 자산별로 그룹화
            markets_with_anomalies = {}
            for anomaly in anomalies:
                market = anomaly['market_name']
                if market not in markets_with_anomalies:
                    markets_with_anomalies[market] = []
                markets_with_anomalies[market].append(anomaly)

            f.write(f"【 이상치 발견 자산: {len(markets_with_anomalies)}개 】\n\n")

            for market in sorted(markets_with_anomalies.keys()):
                market_anomalies = markets_with_anomalies[market]

                # 전체 시장명 찾기
                full_market_name = None
                for full_name, short_name in MARKET_NAMES.items():
                    if short_name == market:
                        full_market_name = full_name
                        break

                kr_name = MARKET_NAMES_KR.get(full_market_name, market)

                f.write(f"▶ [{market}] {kr_name}\n")
                f.write("-" * 80 + "\n")
                f.write(f"  이상치 탐지 횟수: {len(market_anomalies)}건\n\n")

                # 날짜별로 정렬
                market_anomalies_sorted = sorted(market_anomalies, key=lambda x: x['date'], reverse=True)

                # 최신 포지션 정보
                latest = market_anomalies_sorted[0]
                f.write(f"  【 최신 포지션 ({latest['date'].strftime('%Y-%m-%d')}) 】\n")
                f.write(f"    레버리지펀드: {latest['lev_net']:>10.2f} 만계약 ")
                f.write(f"(변화: {latest['lev_change']:+.2f})\n")
                f.write(f"    자산운용사:   {latest['asset_net']:>10.2f} 만계약 ")
                f.write(f"(변화: {latest['asset_change']:+.2f})\n")
                f.write(f"    전체:         {latest['total_net']:>10.2f} 만계약 ")
                f.write(f"(변화: {latest['total_change']:+.2f})\n\n")

                # 탐지된 이상치 방법
                methods_count = {}
                for anomaly in market_anomalies:
                    method = anomaly['method']
                    methods_count[method] = methods_count.get(method, 0) + 1

                f.write(f"  【 탐지 방법 】\n")
                for method, count in methods_count.items():
                    f.write(f"    • {method} ({count}회)\n")
                    f.write(f"      {ANOMALY_DESCRIPTIONS_SIMPLE[method]}\n")

                # 연속 이상치 여부
                max_consecutive = max([a['consecutive_weeks'] for a in market_anomalies])
                if max_consecutive >= 3:
                    f.write(f"\n  ⚠ 주의: 최대 {max_consecutive}주 연속 이상치 발생\n")

                f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("End of Anomaly Detection Report\n")

    print(f"✓ 이상치 탐지 데이터 저장: {filename}")
    return filename

# ========================================================================================
# 5. GPT API 연동
# ========================================================================================

def create_gpt_prompt():
    """GPT API에 전달할 프롬프트 생성"""
    prompt = """당신은 글로벌 금융시장 분석 전문가입니다.

아래 두 개의 데이터를 분석하여, 경영진에게 보고할 주간 CFTC 포지션 리포트를 작성해주세요.

【 작성 가이드라인 】

1. 톤앤매너
   - 전문적이고 객관적인 투자 전문가 톤 유지
   - 과장되거나 주관적인 해석 배제
   - 데이터 기반의 팩트 중심 서술

2. 구성
   - 전체 요약 (2-3문장)
   - 이상치 발생 자산 상세 분석
   - 정상 범위 자산 간략 언급

3. 이상치 자산 서술 방식
   - 자산명 및 최신 포지션 수치
   - 탐지된 이상 신호 설명 (전문 용어 X, 쉬운 설명)
   - 변화의 방향성 (매수 증가/감소, 과매수/과매도 등)
   - 연속 발생 시 언급

4. 금지 사항
   - 미래 가격 전망이나 투자 권유
   - 과도한 해석이나 추측
   - "심각하다", "위험하다" 등 과장된 표현
   - 전문 용어 나열 (이상치 탐지 기법명 등)

5. 포맷
   - 명확한 섹션 구분
   - 불릿 포인트 활용
   - 수치는 정확하게 표기
   - 한글 작성

【 출력 예시 구조 】

===========================================
CFTC 주간 선물 포지션 리포트
===========================================

기준일: YYYY년 MM월 DD일 (화요일)

【 전체 요약 】
(이번 주 전반적인 포지션 동향을 2-3문장으로 요약)

【 주요 이상 신호 발생 자산 】

1) 자산명 (심볼)
   • 최신 포지션: 레버리지펀드 XX만계약, 자산운용사 XX만계약, 전체 XX만계약
   • 변화: 레버리지펀드 +XX만계약, 자산운용사 +XX만계약
   • 이상 신호: (일반인이 이해할 수 있는 설명)
   • 특이사항: (연속 발생, 극단값 등)

2) ...

【 정상 범위 자산 】
(간략하게 나열, 특이사항 없음 언급)

===========================================

위 가이드라인을 준수하여 리포트를 작성해주세요."""

    return prompt

def generate_report_with_gpt(api_key, raw_data_file, anomaly_data_file, output_file='CFTC_Weekly_Report.txt'):
    """
    GPT API를 호출하여 주간 리포트 생성

    Args:
        api_key: OpenAI API 키
        raw_data_file: Raw 포지션 데이터 파일명
        anomaly_data_file: 이상치 데이터 파일명
        output_file: 출력 파일명
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("⚠ OpenAI 패키지가 설치되지 않았습니다.")
        print("  pip install openai 명령으로 설치해주세요.")
        return None

    # 파일 읽기
    with open(raw_data_file, 'r', encoding='utf-8') as f:
        raw_data = f.read()

    with open(anomaly_data_file, 'r', encoding='utf-8') as f:
        anomaly_data = f.read()

    # GPT 프롬프트
    system_prompt = create_gpt_prompt()

    user_message = f"""【 데이터 1: 최신 포지션 데이터 】

{raw_data}

【 데이터 2: 이상치 탐지 결과 】

{anomaly_data}

위 데이터를 바탕으로 주간 리포트를 작성해주세요."""

    print("📤 GPT API 호출 중...")

    try:
        client = OpenAI(api_key=api_key)

        response = client.chat.completions.create(
            model="gpt-4o",  # 또는 "gpt-4-turbo", "gpt-3.5-turbo"
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.3,  # 객관성 유지
            max_tokens=3000
        )

        report = response.choices[0].message.content

        # 파일 저장
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"✓ GPT 리포트 생성 완료: {output_file}")
        print("\n" + "="*80)
        print(report)
        print("="*80 + "\n")

        return report

    except Exception as e:
        print(f"❌ GPT API 호출 실패: {e}")
        return None

# ========================================================================================
# 6. 시각화
# ========================================================================================

def create_anomaly_chart(market_data, market_name, anomalies, lookback_weeks=30):
    """개별 자산 이상치 차트 생성"""

    cutoff_date = market_data.index.max() - pd.DateOffset(weeks=lookback_weeks)
    plot_data = market_data[market_data.index > cutoff_date]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})

    # 상단: 포지션 차트
    ax1.plot(plot_data.index, plot_data['Lev Fund Net'],
             color='black', linewidth=1.5, label='레버리지펀드', zorder=2)
    ax1.plot(plot_data.index, plot_data['Asset Mgr Net'],
             color='coral', linewidth=1.5, label='자산운용사', zorder=2)
    ax1.plot(plot_data.index, plot_data['Total Net'],
             color='gray', linewidth=2, label='전체 순포지션', zorder=2)

    ax1.axhline(y=0, linestyle='--', color='gray', alpha=0.8, zorder=1)
    ax1.set_title(f'{market_name} - COT 포지션 및 이상치', fontsize=14, fontweight='bold')
    ax1.set_ylabel('순포지션 (만계약)', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3, zorder=0)

    # 이상치 표시
    colors = {'Z-Score (포지션)': 'red', 'Z-Score (변화)': 'blue',
              'Isolation Forest': 'green', 'DBSCAN': 'purple',
              'Position Limits': 'orange'}

    date_anomalies = defaultdict(list)
    for anomaly in anomalies:
        date_anomalies[anomaly['date']].append(anomaly)

    y_range = plot_data['Total Net'].max() - plot_data['Total Net'].min()
    offset_size = y_range * 0.02

    for date, date_anoms in date_anomalies.items():
        if date not in plot_data.index:
            continue
        base_y = plot_data.loc[date, 'Total Net']

        for i, anomaly in enumerate(date_anoms):
            method = anomaly['method']
            color = colors.get(method, 'black')
            y_offset = (i - len(date_anoms)/2 + 0.5) * offset_size

            ax1.scatter(date, base_y + y_offset, s=100, color=color, marker='*',
                       alpha=0.8, edgecolors='black', linewidth=0.5, zorder=5)

    # 하단: 탐지 방법별 타임라인
    unique_methods = list(set([a['method'] for a in anomalies]))

    for i, method in enumerate(unique_methods):
        method_anomalies = [a for a in anomalies if a['method'] == method]
        dates = [a['date'] for a in method_anomalies if a['date'] in plot_data.index]

        if dates:
            ax2.scatter(dates, [i+1]*len(dates), s=60,
                       color=colors.get(method, 'black'), label=method)

    if unique_methods:
        ax2.set_ylabel('탐지 방법', fontsize=12)
        ax2.set_yticks(range(1, len(unique_methods)+1))
        ax2.set_yticklabels(unique_methods, fontsize=9)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)

    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.get_xticklabels(), rotation=45)

    plt.tight_layout()
    return fig

# ========================================================================================
# 7. 메인 실행 함수
# ========================================================================================

def run_weekly_cot_analysis(api_key=None, recent_days=30, create_charts=True):
    """
    주간 COT 이상치 분석 실행

    Args:
        api_key: OpenAI API 키 (없으면 GPT 리포트 생성 스킵)
        recent_days: 최근 며칠 데이터 분석할지
        create_charts: 차트 생성 여부
    """
    print("\n" + "="*80)
    print("CFTC COT 주간 이상치 탐지 및 리포트 생성 시스템 v2")
    print("="*80 + "\n")

    # 1. 한글 폰트 설정
    setup_korean_font()

    # 2. COT 데이터 로딩
    cot_data = load_cot_data_all_markets(MARKETS)

    # 3. 이상치 탐지
    print(f"\n🔍 이상치 탐지 시작 (최근 {recent_days}일)...")
    all_anomalies = []

    for market in MARKETS:
        market_data = cot_data[cot_data['Market_and_Exchange_Names'] == market].copy()
        market_name = MARKET_NAMES[market]

        if len(market_data) > 0:
            anomalies = detect_market_anomalies(market_data, market_name, recent_days)
            all_anomalies.extend(anomalies)

            if len(anomalies) > 0:
                print(f"  • {market_name}: {len(anomalies)}건 발견")

    print(f"\n✓ 총 {len(all_anomalies)}건의 이상치 탐지 완료")

    # 4. 데이터 저장
    print("\n💾 데이터 저장 중...")
    raw_file = save_raw_position_data(cot_data)
    anomaly_file = save_anomaly_data(all_anomalies)

    # 5. GPT 리포트 생성
    report = None
    if api_key:
        print("\n🤖 GPT 리포트 생성 중...")
        report = generate_report_with_gpt(api_key, raw_file, anomaly_file)
    else:
        print("\n⚠ API 키 미제공 - GPT 리포트 생성 스킵")
        print("  수동으로 다음 파일을 GPT에 업로드하여 리포트 생성 가능:")
        print(f"  1) {raw_file}")
        print(f"  2) {anomaly_file}")

    # 6. 차트 생성
    if create_charts and len(all_anomalies) > 0:
        print("\n📊 차트 생성 중...")
        pdf_filename = f'CFTC_Anomaly_Charts_{datetime.now().strftime("%Y%m%d")}.pdf'

        with PdfPages(pdf_filename) as pdf:
            markets_with_anomalies = set([a['market_name'] for a in all_anomalies])

            for market_name in sorted(markets_with_anomalies):
                # 전체 시장명 찾기
                full_market_name = None
                for full_name, short_name in MARKET_NAMES.items():
                    if short_name == market_name:
                        full_market_name = full_name
                        break

                if full_market_name is None:
                    continue

                market_data = cot_data[cot_data['Market_and_Exchange_Names'] == full_market_name].copy()
                market_anomalies = [a for a in all_anomalies if a['market_name'] == market_name]

                fig = create_anomaly_chart(market_data, market_name, market_anomalies,
                                          lookback_weeks=int(recent_days/7))
                pdf.savefig(fig, bbox_inches='tight', dpi=150)
                plt.close(fig)

        print(f"✓ 차트 저장 완료: {pdf_filename}")

    # 7. 요약
    print("\n" + "="*80)
    print("분석 완료 요약")
    print("="*80)
    print(f"분석 자산 수: {len(MARKETS)}")
    print(f"이상치 발견 자산 수: {len(set([a['market_name'] for a in all_anomalies]))}")
    print(f"총 이상치 건수: {len(all_anomalies)}")

    if len(all_anomalies) > 0:
        method_counts = {}
        for anomaly in all_anomalies:
            method = anomaly['method']
            method_counts[method] = method_counts.get(method, 0) + 1

        print("\n방법별 이상치 건수:")
        for method, count in sorted(method_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  • {method}: {count}건")

    print("\n생성된 파일:")
    print(f"  1) {raw_file} - Raw 포지션 데이터")
    print(f"  2) {anomaly_file} - 이상치 탐지 결과")
    if report:
        print(f"  3) CFTC_Weekly_Report.txt - GPT 생성 리포트")
    if create_charts and len(all_anomalies) > 0:
        print(f"  4) {pdf_filename} - 이상치 차트")

    print("\n" + "="*80 + "\n")

    return {
        'cot_data': cot_data,
        'anomalies': all_anomalies,
        'raw_file': raw_file,
        'anomaly_file': anomaly_file,
        'report': report
    }

# ========================================================================================
# 8. 실행 예시
# ========================================================================================

if __name__ == "__main__":
    # API 키 설정 (환경변수 또는 직접 입력)
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', None)

    # API 키가 없으면 입력 받기
    if OPENAI_API_KEY is None:
        print("OpenAI API 키를 입력하세요 (엔터 시 스킵):")
        user_input = input().strip()
        if user_input:
            OPENAI_API_KEY = user_input

    # 실행
    results = run_weekly_cot_analysis(
        api_key=OPENAI_API_KEY,
        recent_days=30,  # 최근 30일 분석
        create_charts=True
    )
