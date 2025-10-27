# CFTC COT 이상치 탐지 시스템 - 빠른 시작 가이드

## 🚀 5분 안에 시작하기

### Google Colab 사용 (권장)

#### 1단계: 파일 업로드
```
1. Google Colab 접속 (https://colab.research.google.com/)
2. "파일" → "노트북 업로드"
3. CFTC_COT_Anomaly_Detection_v2.ipynb 선택
```

#### 2단계: OpenAI API 키 준비 (선택)
```
https://platform.openai.com/api-keys 에서 API 키 발급
(없어도 실행 가능 - 수동 리포트 생성)
```

#### 3단계: 실행
```
"런타임" → "모두 실행"
→ API 키 입력 프롬프트에 키 입력 (또는 엔터로 스킵)
```

#### 4단계: 결과 확인
```
- 콘솔에서 이상치 요약 확인
- 왼쪽 파일 탭에서 생성된 파일 다운로드
```

**완료!** 🎉

---

## 📁 생성되는 파일

### 필수 출력 (항상 생성)
- `CFTC_Raw_Position_Data.txt` - 최신 포지션 데이터
- `CFTC_Anomaly_Detection.txt` - 이상치 탐지 결과

### 선택 출력
- `CFTC_Weekly_Report.txt` - GPT 생성 리포트 (API 키 제공 시)
- `CFTC_Anomaly_Charts_YYYYMMDD.pdf` - 이상치 차트

---

## 🔑 API 키 없이 사용하기

### 방법 1: ChatGPT 웹 사용 (무료)

1. 코드 실행 → TXT 파일 2개 생성
2. ChatGPT 웹 (https://chat.openai.com/) 접속
3. 다음 프롬프트 복사:

```
당신은 글로벌 금융시장 분석 전문가입니다.

아래 두 개의 데이터를 분석하여, 경영진에게 보고할 주간 CFTC 포지션 리포트를 작성해주세요.

작성 가이드라인:
1. 전문적이고 객관적인 투자 전문가 톤 유지
2. 과장되거나 주관적인 해석 배제
3. 데이터 기반의 팩트 중심 서술
4. 전문 용어는 일반인도 이해 가능하게 설명
5. 미래 전망이나 투자 권유 금지

【 데이터 1: 최신 포지션 데이터 】
(여기에 CFTC_Raw_Position_Data.txt 내용 붙여넣기)

【 데이터 2: 이상치 탐지 결과 】
(여기에 CFTC_Anomaly_Detection.txt 내용 붙여넣기)
```

4. 파일 내용 붙여넣기 → 전송

---

## ⚙️ 주요 설정 조정

### 분석 기간 변경
```python
run_weekly_cot_analysis(
    recent_days=30,  # 30일 → 60일, 90일 등
)
```

### 이상치 탐지 민감도 조정
```python
# Z-Score threshold (낮을수록 민감)
detect_zscore_anomalies(series, threshold=3.0)  # 기본값
detect_zscore_anomalies(series, threshold=2.5)  # 더 민감

# Position Limits (낮을수록 민감)
analyze_position_limits(series, critical_threshold=0.9)  # 기본값
analyze_position_limits(series, critical_threshold=0.85)  # 더 민감
```

### 특정 자산만 분석
```python
MARKETS = [
    'EURO FX - CHICAGO MERCANTILE EXCHANGE',
    'GOLD - COMMODITY EXCHANGE INC.',
    # 원하는 자산만 포함
]
```

---

## 📅 매주 실행 프로세스

### 권장 스케줄
```
금요일 오후 (CFTC 데이터 공개 후)
또는
토요일 오전
```

### 체크리스트
- [ ] Colab 노트북 열기
- [ ] "런타임" → "모두 실행"
- [ ] 완료 대기 (약 5-10분)
- [ ] 콘솔에서 이상치 요약 확인
- [ ] 생성된 파일 다운로드
- [ ] GPT 리포트 검토 (또는 수동 생성)
- [ ] 경영진에게 보고

---

## 🐛 자주 발생하는 오류

### "ModuleNotFoundError"
```bash
# 해결: 패키지 재설치
!pip install cot-reports yfinance openai scikit-learn --upgrade
```

### "한글이 깨져요"
```bash
# 해결: 폰트 재설치
!apt-get install -y fonts-nanum
!fc-cache -fv

# 런타임 재시작
```

### "API 호출 실패"
```
- API 키 확인
- 크레딧 잔액 확인
- 네트워크 연결 확인
```

---

## 💰 비용 안내

### OpenAI API 비용 (GPT-4o 기준)
```
주간 1회 실행: ~$0.05-0.15
월간 비용: ~$0.60 (주 4회)

절감 팁: GPT-3.5-turbo 사용 시 ~$0.01/회
```

### 무료 대안
```
ChatGPT 웹 + Plus 구독 ($20/월)
→ 무제한 GPT-4 사용 가능
```

---

## 📞 도움말

### 더 자세한 정보
- 전체 매뉴얼: `README_v2.md` 참고
- 예시 파일: `example_output_*.txt` 참고

### 문의
- 이슈: GitHub Issues
- 코드 수정: 주석 참고

---

**빠른 시작 가이드 v2.0**
**최종 업데이트**: 2025-10-27
