# 실린더 압력과 붐 경사각으로 추정한 유압 크레인 붐의 피로 손상도

본 연구에서는 두 질문을 다룬다. 첫째, 하중을 입력하지 않고 실린더 챔버 압력 네 개와 붐 경사각 두 개만으로 유압 크레인
붐의 피로 손상도를 추정할 수 있으며, 그 보정에 몇 회의 운전이 필요한가. 둘째, 같은 신호로 변형률을 학습하는 시퀀스 모델,
즉 학습 기반 가상 센서는 학습에 없던 무거운 하중으로 외삽할 수 있는가. 할 수 없다면 원인은 무엇이며 어떻게 보완하는가.
데이터는 LUT University의 실험실 유압 크레인 PATU 655에서 측정한 공개 데이터 PATU655Stress이다. 이 저장소는
『드라이브·컨트롤』 투고 원고의 계산을 담는다.

압력과 경사각만으로도 손상도를 추정할 수 있다. 정적 평형에서 실린더 힘은 각 챔버 압력에 수압 면적을 곱한 값이고 붐의
굽힘 모멘트를 지지하므로, 고정 자세에서 게이지 변형률은 압력의 1차식이며 계수와 상수항은 자세의 함수이다. 이 형태의
정역학 모델을 하중 하나를 제외하고 보정해 그 하중의 운전을 추정하면, 예측 손상도의 합을 측정 손상도의 합으로 나눈
손상비가 0.92~1.05이다. 보정에는 세 하중에서 고르게 추출한 운전 20회, 약 95분이면 충분하며, 이 운전량은 추출을 새로
반복한 사후 분석으로 정한다. 계단 운전의 m = 5 측정 손상은 278 kg에서 공급 압력 100 bar로 운전한 두 회에 몰려 있지만,
이 두 운전을 제외해도 계단 운전의 손상비는 0.88~0.93이다.

반면 시퀀스 모델이 변형률을 직접 출력하면 무거운 하중으로 외삽하지 못한다. 학습에서 제외한 278 kg의 손상비(m = 5)는 같은
운전으로 보정한 정역학 모델이 0.95~0.96이지만, 다섯 신경망의 직접 출력은 0.47~0.75이다. 학습 하중 근처에서는 변형률
정확도가 서로 비슷하다. 직접 출력에는 고정 자세에서 변형률을 압력의 1차식으로 묶는 구조가 없으므로, 학습한 힘 수준을
넘어 압력이 커져도 출력이 정역학 모델만큼 커지지 않는다. 그 결과 응력 사이클 범위가 작게 추정되고, 큰 사이클이 지배하는
m = 5 손상비가 가장 크게 떨어진다. 278 kg의 m = 5 손상은 대부분 100 bar 운전 두 회에서 나오며, 공급 압력이 학습과 같은
90 bar 운전에서는 직접 출력이 0.72~0.90, 정역학 모델이 0.96~1.00이다. 정역학 헤드는 신경망이 경사각과 압력 방향만 보고
압력별 계수와 자세 항을 내며, 그 계수에 압력을 곱해 변형률을 만든다. 이 헤드로 바꾸면 278 kg 손상비(m = 5)가
0.86~1.06으로 회복된다. 다만 압력이 크게 진동하는 180 kg 운전 하나에서 안정한 헤드는 LSTM 헤드뿐이다. 모든 값의 출처는
실험실 크레인 한 대이며, 운전은 대부분 계단 운전이고 선회가 없다.

## 계산 흐름

```mermaid
flowchart LR
    data["data/<br/>운전, 기준 변형률,<br/>보정 추출"]
    strain["strain/<br/>정역학 모델, 센서 조합,<br/>같은 자세 비교"]
    damage["damage/<br/>rainflow 계수와 Miner 법칙,<br/>손상비"]
    calibration["calibration/<br/>보정 운전량,<br/>가벼운 하중 보정"]
    sequence["sequence/<br/>시퀀스 모델, 정역학 헤드,<br/>배율 시험"]
    results[("results/")]
    figures["figures/"]
    data --> strain --> damage --> calibration
    damage --> sequence
    strain --> sequence
    strain --> results
    damage --> results
    calibration --> results
    sequence --> results
    results --> figures
```

각 단계 폴더에는 그 단계의 계산과, 그 단계의 표를 `results/` 아래 같은 이름의 폴더에 저장하는 스크립트가 있다. 아래
문단은 각 표를 만드는 스크립트와 그 양을 정의한다.

`data/`는 운전 108회를 읽는다. 하중은 95, 148, 180, 278 kg이고 운전 수는 각각 29, 2, 44, 33회이다. 리프트 밸브 명령을
계단 모양으로 바꾸거나 일정하게 두는 계단 운전이 99회이고 궤적 운전이 9회이며, 계단 운전 가운데 9회는 명령이 일정하다. 계단 운전의 공급 압력은 대부분
80~90 bar이며, 278 kg 계단 운전 13회만 100~130 bar이다. 148 kg 운전 2회는 보정 추출에 쓰지 않는다. 입력은 리프트
실린더와 지브 실린더의 양쪽 챔버 압력(채널 PA1, PB1, PA2, PB2)과 리프트 붐과 지브의 경사각이다. 경사각은 자이로
각속도와 어긋나는 급변을 걸러 낸 뒤 2 Hz로 저역 필터링한다. 중복 저장된 프레임을 제거하면 표본화 주파수는 57.7 Hz이다.

변형률은 리프트 붐의 게이지 1, 4, 5와 지브의 게이지 2를 쓰며, 채널 이름은 리프트 붐 게이지가 `Strain1LTL`,
`Strain4LTRClose`, `Strain5LTRFar`, 지브 게이지가 `Strain2TTop`이다. 데이터 논문 본문은 게이지 5를 지브 게이지로 적지만,
채널 이름과 데이터 논문 그림 3의 배치는 게이지 2를 지브에 둔다. 짧은 전기 스파이크만 제거한 측정 변형률(코드의 `R_min`)을
기준으로 삼고, 잡음 수준인 게이지 3은 여러 게이지에 동시에 나타나는 스파이크를 찾는 데만 쓴다. run 6은 가장 큰 리프트
밸브 계단 명령으로 붐이 크게 진동하는 180 kg 운전이다(코드의 `RUN6`).

`strain/`은 정역학 모델(코드의 `M0`)을 만든다. 정역학 모델은 게이지마다 두 경사각과 그 차의 cos, sin 기저 및 각 압력에
이 기저를 곱한 항으로 변형률을 릿지 회귀한다(`strain/inputs.py`, `strain/map.py`). 리프트 실린더 힘은 피스톤 측 압력과
면적의 곱에서 로드 측 압력과 면적의 곱을 뺀 값이다. `strain/physics.py`는 정역학 관계를 모델 없이 데이터에서 확인한다. 두
붐의 자이로 각속도가 ±1 s 동안 1 °/s 미만인 준정적 표본을 자세 구간과 하중으로 묶고, 95 kg과 180 kg의 구간 중앙값으로
하중과 실린더 힘, 힘과 변형률 사이의 직선을 맞춰 278 kg을 예측한다(`statics_lines.csv`). 같은 스크립트는 붐 1차 모드
주파수도 구한다(`boom_mode.csv`). 같은 자세는 리프트 경사각을 5° 간격으로, 리프트 붐에 대한 지브 각을 10° 간격으로 나눈
구간이다. `strain/force_ratio.py`는 같은 자세에서 278 kg과 180 kg의 실린더 힘 비, 같은 자세의 학습 최댓값을 넘는 278 kg
표본, 학습 데이터의 어느 사이클보다 큰 사이클의 손상 비율, 압력 방향의 학습 범위 포함 여부를 구한다. 압력 방향은 네 챔버
압력 벡터의 방향 p/|p|이다. `strain/sensors.py`는 경사각을 제외한 입력 조합을 평가한다.

`damage/`는 손상도와 손상비를 계산한다. 손상도는 변형률을 차단 주파수 fc의 4차 Butterworth 영위상 필터로 거르고 응력으로
바꾼 뒤, rainflow 계수법으로 얻은 사이클에 S-N 기울기 m을 적용해 Miner 법칙으로 합한 값이다. 반 사이클은 0.5로 세고,
범위가 5 µε 미만인 사이클은 걸러 낸다. fc는 2 Hz와 5 Hz, m은 3과 5를 쓴다. 붐의 1차 모드가 1.88~3.72 Hz이므로 5 Hz
차단은 붐 진동을 손상에 대부분 남기고, 2 Hz 차단은 일부만 남긴다. S-N 상수를 쓰지 않으므로 손상비만 보고한다. 손상비는
예측 손상도의 합을 측정 손상도의 합으로 나눈 값이며, 합은 네 게이지와 해당 운전 전체에 걸친다. 손상은 대부분 리프트 붐
게이지에서 나오므로 이 합은 사실상 리프트 붐의 손상비이다. `damage/ratio.py`는 운전별 측정 손상도와 하중 제외 예측
손상도를 `run_damage.csv`에, 계단 운전 손상이 가장 큰 두 운전을 제외한 손상비를 `ratio_without_largest_runs.csv`에
저장한다.

`calibration/`은 보정에 필요한 운전 수를 정한다. 추출은 95, 180, 278 kg에서 거의 같은 수만큼 고른 운전 K회이며, 한 추출로
정역학 모델을 보정하고 나머지 운전으로 손상비를 구한다(`calibration/budget.py`). 운전 수마다 미리 정한 추출 30개의 손상비
중앙값이 [0.9, 1.1]에 있고 그 90 % 이상이 [0.8, 1.2]에 있는 조건을 네 (fc, m) 조합 모두에서 만족하면 기준을 만족한
것으로 본다(코드의 `converged`). 이 기준은 보정 운전량 곡선을 계산하기 전에 정한 것이다. `calibration/fresh_draws.py`는
두 시드로 추출 150개씩을 새로 만들고, 그 가운데 30개를 무작위로 고르는 시행을 2만 번 반복해 기준을 만족하는 비율을 구한다.
`calibration/light_to_heavy.py`는 95 kg 운전 10회로 보정한 추출 30개를 180 kg과 278 kg에서 평가한다.

`sequence/`는 시퀀스 모델을 학습하고 외삽을 시험한다. 각 모델은 압력 네 개와 경사각 두 개의 시계열로 네 게이지의 변형률을
예측하며, 95, 180, 278 kg 가운데 하중 하나를 학습에서 제외하고 시드 20~22로 세 번 학습한다(`sequence/train.py`). 학습은
AdamW(학습률 1e-3, 가중치 감쇠 1e-2)로 윈도우 64개씩 10,000 단계 하고, 500 단계마다 검증 운전 8회의 MSE가 가장 작은
체크포인트를 쓴다. 신경망은 Transformer, LSTM, Mamba-2, 선형 시불변 상태공간 모델(LTI SSM), ReLU 시간 합성곱
신경망(TCN)이며, 폭은 64이다(코드 이름 `transformer`, `lstm`, `mamba2`, `lti_ssm`, `relu_tcn`, `sequence/networks.py`).
Transformer, Mamba-2, LTI SSM은 입력이 출력으로 바로 가는 선형 경로 옆에 정규화 층을 거치는 분기를 두며, Transformer의
정규화 층은 LayerNorm이다. 학습 하중 근처의 정확도는 95 kg과 180 kg을 각각 제외한 학습에서 그 하중으로 평가한다.

직접 출력에서는 신경망이 변형률을 바로 낸다. 정역학 헤드에서는 신경망이 경사각과 압력 방향만 입력받아 압력별 계수와 자세
항을 내고, 변형률은 계수와 압력의 곱에 자세 항을 더해 구한다(`sequence/models.py`). 따라서 고정 자세와 압력 방향에서 헤드의
출력은 압력 크기의 1차식이다. LSTM 헤드를 뺀 네 헤드는 계수를 g = a + b tanh(o)로 제한하며, a와 b는 압력과 게이지마다
학습한다. 대조 모델은 압력 크기도 입력받는 헤드, 윈도우마다 입력 크기를 정규화하는 RevIN(reversible instance
normalization) 방식, 고정 자세에서 출력의 압력 항이 압력에 1차 동차가 되도록 만든 Homogeneous TCN, 사전학습 Chronos-2 인코더를
쓰는 직접 출력과 헤드이다. 95 kg과 180 kg을 각각 제외한 학습에서 리프트 붐 변형률 R²의 시드 중앙값이 정역학 모델보다
0.02 넘게 낮은 모델은 해석하지 않으며, Chronos-2의 직접 출력과 RevIN 방식이 여기에 해당한다. 헤드의 회복 구간 [0.85,
1.15]는 Mamba-2, LTI SSM, ReLU TCN 행을 학습하기 전에 정했지만, Transformer와 LSTM 헤드의 이전 결과를 본 뒤였다
(`sequence/table.py`). `sequence/head_coefficients.py`는 run 6에서 헤드가 내는 계수와, 계수를 다른 180 kg 운전의 범위로
제한한 손상비를 기록한다.

배율 시험(`sequence/scaling.py`)에서는 학습에 쓴 180 kg 운전 12회의 압력만 s배로 높이고 경사각은 그대로 둔다. s = 1.3은
같은 자세에서 278 kg 힘이 180 kg 힘의 1.24배인 것보다 조금 큰 값이다. 손상 이득 d5(s)는 모델의 리프트 붐 m = 5 손상
증가비를 정역학 모델의 증가비로 나눈 값이고, 변형률 이득 γ(코드의 `g`)는 모델의 변형률 증가분을 정역학 모델의 압력 항
증가분에 최소제곱으로 사영한 계수이다. 과소 추정 폭은 리프트 붐 m = 5에서 정역학 모델 대비 278 kg 손상비가 1에 못 미치는
정도이며, 1 − d5(1.3)이 그 가운데 차지하는 비율을 구한다(`scaling_deficit.csv`). 처음 고른 12회인 사전 지정 집합에서는
run 6 하나가 손상의 절반을 차지하므로, 이를 본 뒤 run 6을 제외하고 다시 고른 재선택 집합의 값을 사후 분석으로 보고한다.
d5(1.3)과 278 kg 손상비의 순위 상관은 직접 출력 15개(다섯 모델, 세 시드)와 모델별 중앙값 다섯 점으로 구한다
(`sequence/table.py`). 순위 상관의 문턱 0.7도 Transformer와 LSTM의 이전 결과를 본 뒤, 나머지 세 모델을 학습하기 전에
정했다.

`figures/paper.py`는 `results/`의 표를 읽어 그림 네 개와 표 하나를 `paper/figs/`와 `paper/tables/`에 저장하며, 이
스크립트도 `PATU655_DIR`이 필요하다.

## 결과

경로는 `results/` 기준이다. 범위는 행에 적은 모델과 조건 안에서 시드, 추출, 학습에서 제외한 하중에 걸친 최솟값과
최댓값이다. 시퀀스 모델의 손상비는 fc 5 Hz에서 구한다. 사후 분석인 값은 따로 표시한다.

### 278 kg 외삽의 성격

278 kg으로의 외삽의 대상은 압력 값의 범위보다 같은 자세의 힘 수준과 큰 응력 사이클이다. 278 kg에서도 리프트 붐 게이지의
정역학 관계는 선형으로 유지되고, 개별 표본의 압력과 힘은 대부분 같은 자세의 학습 최댓값 안에 있다. 그러나 같은 자세의
실린더 힘 중앙값은 180 kg의 1.24배이고, 278 kg의 m = 5 손상은 절반 이상이 학습 데이터의 어느 사이클보다 큰 사이클에서
발생한다.

| 결과 | 값 | 파일 |
|---|---|---|
| 준정적 표본의 95, 180 kg 구간 중앙값으로 맞춘 직선이 예측한 278 kg 실린더 힘의 상대 오차, 자세 구간 41개의 중앙값 | +0.8 % | `strain/statics_lines.csv` |
| 같은 방식으로 예측한 게이지 1, 4, 5 변형률의 상대 오차 | −1.9, −1.5, −0.7 % | `strain/statics_lines.csv` |
| 같은 자세에서 278 kg 리프트 실린더 힘을 180 kg 실린더 힘으로 나눈 값의 중앙값 | 1.24 | `strain/force_ratio.csv` |
| 같은 자세의 학습 데이터 최댓값을 넘는 278 kg 표본, 실린더 힘과 압력 네 개 가운데 최대 | 7.3 % | `strain/same_pose_envelope.csv` |
| 학습 데이터의 어느 사이클보다 큰 사이클이 278 kg의 m = 5 손상에서 차지하는 비율, 네 게이지 | 51~63 % | `strain/cycles_beyond_training.csv` |

### 정역학 모델

정역학 모델은 보정에서 제외한 하중의 손상도를 정확히 추정하며, 계단 운전 손상이 가장 큰 두 운전을 제외해도 손상비는
기준 안에 남는다. 하중별 손상비는 운전이 두 번뿐인 148 kg과 run 6이 있는 180 kg에서 더 흩어진다. 경사각 없이 압력만 쓰면
리프트 붐 손상을 과대 추정하므로, 계수가 자세에 따라 달라지는 정역학 형태가 필요하다.

미리 정한 추출은 운전 10회에서 기준을 겨우 만족하며, 추출을 새로 반복하면 20회에서 안정적으로 만족한다. 95 kg만으로
보정해도 실린더 힘 중앙값이 95 kg의 1.7배인 278 kg의 손상비 중앙값은 기준 안에 든다. 그러나 추출 간 산포가 크고, 180 kg의
m = 5 손상비는 기준을 벗어난다.

| 결과 | 값 | 파일 |
|---|---|---|
| 하중 제외 손상비, 계단·궤적 운전 각각, 두 fc와 두 m에 걸쳐 | 0.92~1.05 | `damage/ratio.csv` |
| 계단 운전 측정 손상 가운데 278 kg 100 bar 운전 두 회의 비율, fc 5 Hz, m = 5 | 67 % | `damage/ratio_without_largest_runs.csv` |
| 그 두 운전을 제외한 계단 운전 / 278 kg 운전의 손상비(사후 분석) | 0.88~0.93 / 0.90~0.95 | `damage/ratio_without_largest_runs.csv` |
| 하중별 손상비 | 0.84~1.33 | `damage/ratio_payload.csv` |
| 278 kg 제외 보정의 278 kg 손상비 | 0.93~1.00 | `damage/ratio_payload.csv` |
| 경사각 없이 압력만 쓴 모델의 리프트 붐 손상비, 20회 추출 30개의 중앙값, m = 3 / m = 5 | 1.22~1.24 / 1.52~1.54 | `strain/sensors.csv` |
| 미리 정한 추출 30개가 기준을 만족하는 가장 작은 운전 수와 그 운전 시간, 30개 가운데 27개가 [0.8, 1.2] 안 | 10회, 44분 | `calibration/budget.csv` |
| 새로 만든 추출에서 30개를 고르는 시행이 기준을 만족하는 비율, 운전 10 / 15 / 20회(사후 분석) | 27~34 / 77~85 / 95~99 % | `calibration/fresh_draws_summary.csv` |
| 20회 추출의 총 운전 시간 | 94.0~95.5분 | `calibration/fresh_draws_summary.csv` |
| 95 kg 운전 10회로 보정한 추출의 278 kg 손상비 중앙값 | 0.92~0.99 | `calibration/light_to_heavy.csv` |
| 같은 추출 가운데 m = 5에서 [0.8, 1.2]에 드는 비율, 278 kg / 180 kg | 80~87 / 47~70 % | `calibration/light_to_heavy.csv` |
| 자세를 맞추지 않은 실린더 힘 중앙값의 비, 278 kg / 95 kg | 1.7 | `calibration/light_to_heavy_coverage.csv` |

### 직접 출력의 과소 추정과 그 원인

직접 출력이 278 kg 손상을 과소 추정하는 것은 고정 자세에서 출력이 압력과 함께 정역학 모델만큼 커지는 구조가 없기
때문이다. 학습 하중 근처에서는 직접 출력이 정역학 모델만큼 정확하므로, 이 차이는 학습한 힘 수준을 넘을 때에만 드러난다.
278 kg 계단 운전 13회는 학습에 없는 100~130 bar로 운전했지만, 공급 압력이 학습과 같은 90 bar 운전에서도 과소 추정이
남는다. 이 90 bar 운전의 같은 자세 힘 비도 100~130 bar 운전과 비슷하므로, 과소 추정은 공급 압력보다 힘 수준을 따른다.
압력만 높인 배율 시험에서도 직접 출력의 손상은 정역학 모델만큼 커지지 않는다. Transformer에서는 분기가 선형 경로와 반대
방향으로 응답해 증가를 상쇄하며, 이 상쇄는 LayerNorm을 제거해도 남으므로 정규화만의 효과가 아니다.

배율 시험의 1 − d5(1.3)은 리프트 붐 m = 5 과소 추정 폭의 일부를 설명한다. d5(1.3)은 직접 출력을 Transformer와 ReLU
TCN(약 0.79), LSTM, Mamba-2, LTI SSM(약 0.70)의 두 무리로 나누고, 이 순서는 278 kg 전체 운전의 m = 5 손상비 순서와 맞는다.
그러나 m = 3이나 90 bar 운전의 손상비와는 순위 상관이 없으므로, 이 순위 예측은 100 bar 운전 두 회가 지배하는 m = 5 손상에
한정된다.

| 결과 | 값 | 파일 |
|---|---|---|
| 278 kg 손상비, 다섯 모델의 직접 출력, m = 3 / m = 5 | 0.68~0.82 / 0.47~0.75 | `sequence/table_backbones.csv` |
| 같은 학습 운전으로 보정한 정역학 모델의 278 kg 손상비(m = 5) | 0.95~0.96 | `sequence/table_backbones.csv` |
| 278 kg m = 5 측정 손상 가운데 100 bar 운전 두 회 / 100~130 bar 계단 운전 13회의 비율, fc 5 Hz | 85 / 91 % | `damage/run_damage.csv` |
| 학습 하중 근처의 리프트 붐 변형률 R² 시드 중앙값, 직접 출력 / 정역학 모델 | 0.90~0.93 / 0.89~0.92 | `sequence/table_backbones.csv` |
| 공급 압력 90 bar인 278 kg 계단 운전 18회의 손상비(m = 5), 직접 출력 / 정역학 모델 | 0.72~0.90 / 0.96~1.00 | `sequence/ratio.csv` |
| 같은 자세 힘 비의 중앙값, 공급 압력 90 bar / 100~130 bar인 278 kg 운전 | 1.20 / 1.26 | `strain/force_ratio_supply.csv` |
| 손상 이득 d5(1.3), 다섯 모델의 직접 출력(재선택 집합) | 0.69~0.83 | `sequence/table_backbones.csv` |
| Transformer의 변형률 이득 γ(1.3), 선형 경로 / 분기(재선택 집합) | 0.77~0.83 / −0.36~−0.29 | `sequence/scaling.csv` |
| LayerNorm을 제거한 Transformer의 분기 이득(재선택 집합) | −0.33~−0.22 | `sequence/scaling.csv` |
| 배율 시험이 설명하는 리프트 붐 m = 5 과소 추정 폭의 비율, 사전 지정 집합 / 재선택 집합 | 34~71 / 60~77 % | `sequence/scaling_deficit.csv` |
| d5(1.3)과 278 kg m = 5 손상비의 순위 상관, 직접 출력 15개, 사전 지정 집합 / 재선택 집합 | 0.80 / 0.86 | `sequence/ranking.csv` |
| 같은 상관, 재선택 집합의 모델별 중앙값 다섯 점(사후 분석) | 0.70 | `sequence/ranking.csv` |
| 같은 상관을 m = 3 / 90 bar 계단 운전의 m = 5 손상비로 구한 값, 직접 출력 15개(사후 분석) | 0.39 / −0.06 | `sequence/ranking.csv` |

### 정역학 헤드

정역학 헤드는 다섯 모델 모두, 모든 시드에서 278 kg 손상비를 회복 구간 안으로 되돌린다. 헤드의 신경망이 보는 압력 방향은
278 kg에서도 학습 데이터의 범위 안에 있고, 압력 크기는 학습한 계수에 곱해져 출력에 들어가기 때문이다. 같은 헤드가 압력
크기도 입력받으면 회복되지 않는다. 고정 자세에서 출력의 압력 항이 압력에 1차 동차인 Homogeneous TCN은 손상 이득이 정역학 모델과
같지만 한 시드에서 회복 구간에 못 미치므로, 1차식 구조만으로는 회복이 보장되지 않는다. Chronos-2 임베딩을 계수의 입력에
더한 헤드도 회복 구간 안에 든다.

압력이 크게 진동하는 run 6에서는 LSTM 헤드만 안정하다. Mamba-2와 LTI SSM은 직접 출력이 안정하므로 이 두 모델의 발산은
헤드에서 생기며, Transformer와 ReLU TCN은 직접 출력도 run 6을 과대 추정한다. run 6에서 리프트 실린더 로드 측 압력은 학습
표준편차의 47배에 이르고, 압력 방향도 다른 운전보다 학습 표본에서 멀다. 사후 분석으로 계수와 자세 항을 다른 180 kg
운전의 범위로 제한하면 Transformer와 LTI SSM 헤드의 발산은 대부분 사라지므로, 이 두 헤드는 학습 데이터에 드문 입력에서
계수가 크게 벗어나 발산하는 것으로 보인다. Mamba-2와 ReLU TCN 헤드의 손상비는 같은 처리 뒤에도 대부분의 시드에서 2
이상이다. 계수를 제한하지 않은 Transformer 헤드도 발산하지만 Transformer는 직접 출력부터 run 6을 과대 추정하므로, 계수
제한과 안정성의 관계는 이 비교로 가릴 수 없다. LSTM 헤드만 안정한 이유는 이 데이터로는 가려낼 수 없다.

| 결과 | 값 | 파일 |
|---|---|---|
| 정역학 헤드의 278 kg 손상비, 다섯 모델, 모든 시드, m = 3 / m = 5 | 0.89~0.99 / 0.86~1.06 | `sequence/table_backbones.csv` |
| 압력 방향이 학습 데이터의 성분별 범위를 벗어난 278 kg 표본 | 534,044개 중 1개 | `strain/pressure_direction_coverage.csv` |
| 압력 크기도 입력받는 헤드의 278 kg 손상비(m = 5), Transformer / LSTM | 0.61~0.71 / 0.74~0.84 | `sequence/ratio.csv` |
| Homogeneous TCN의 278 kg 손상비(m = 5) / 손상 이득 d5(1.3) | 0.82~0.95 / 0.99~1.01 | `sequence/table_backbones.csv` |
| Chronos-2 헤드의 278 kg 손상비(m = 5) | 0.90~0.96 | `sequence/table_backbones.csv` |
| run 6 손상비(m = 5, 180 kg 제외 학습), LSTM 헤드 | 0.90~1.14 | `sequence/table_backbones.csv` |
| 같은 손상비, 나머지 네 헤드 / Chronos-2 헤드 | 2.6~320 / 4.0~13 | `sequence/table_backbones.csv` |
| 같은 손상비, Mamba-2와 LTI SSM의 직접 출력 / Transformer와 ReLU TCN의 직접 출력 | 0.79~1.14 / 1.9~4.1 | `sequence/table_backbones.csv` |
| 같은 손상비, 계수를 제한하지 않은 Transformer 헤드 | 9.2~75 | `sequence/ratio.csv` |
| 리프트 실린더 로드 측 압력을 학습 표준편차로 나눈 값의 최댓값, run 6 / 다른 운전 | 47 / 4.9 | `sequence/head_coefficients.csv` |
| 가장 가까운 학습 표본까지 압력 방향 거리의 99 % 분위수, run 6 / 다른 180 kg 운전 | 0.14 / 0.019 | `strain/pressure_direction_coverage.csv` |
| 계수와 자세 항을 다른 180 kg 운전의 0.5~99.5 % 범위로 제한한 run 6 손상비, Transformer / LTI SSM 헤드(사후 분석) | 0.88~1.27 / 1.1~1.8 | `sequence/head_coefficients.csv` |
| 같은 처리의 run 6 손상비, Mamba-2 / ReLU TCN 헤드(사후 분석) | 1.0~18 / 2.1~13 | `sequence/head_coefficients.csv` |

## 재현

PATU655Stress를 [10.17632/rn5j42rpyr.1](https://doi.org/10.17632/rn5j42rpyr.1)에서 내려받아 CSV 파일을 `raw/` 폴더에
모으고, 그 상위 폴더를 `PATU655_DIR`로 지정한다. `SEQUENCE_MODELS_DIR`은 `sequence.train`이 학습한 모델과 예측을 저장하고
이후 단계가 읽는 폴더이다. 이미 있는 모델은 다시 학습하지 않으므로, 처음부터 실행할 때는 빈 폴더를 지정한다. 모든 명령은
Linux에서 저장소 최상위 폴더를 기준으로 실행한다.

```sh
uv sync
export PATU655_DIR=/path/to/PATU655Stress      # raw/*.csv가 있는 폴더
export SEQUENCE_MODELS_DIR=/path/to/models      # sequence.train이 저장하고 이후 단계가 읽는 폴더
export OMP_NUM_THREADS=1
# 정역학 모델과 데이터 확인(CPU)
uv run python -m strain.physics
uv run python -m strain.force_ratio
uv run python -m damage.ratio
uv run python -m strain.sensors
uv run python -m calibration.budget
uv run python -m calibration.fresh_draws
uv run python -m calibration.light_to_heavy
# 시퀀스 모델(CUDA GPU)
PYTHONPATH=. uv run --script sequence/chronos_embeddings.py   # Chronos-2 모델의 입력
uv run python -m sequence.train
uv run python -m sequence.ratio
uv run python -m sequence.scaling --with-run6
uv run python -m sequence.scaling
uv run python -m sequence.table
uv run python -m sequence.head_coefficients
# 그림, 표, 테스트
uv run python -m figures.paper
uv run pytest
```

정역학 모델의 각 스크립트는 `taskset`이 허용한 CPU마다 작업자를 하나씩 쓰며, BLAS 스레드가 하나이면 반복 실행해도 출력이
바이트 단위로 같다. 시퀀스 모델은 GPU에서 결정론적 커널과 float32로 학습하므로, 같은 GPU와 같은 소프트웨어 버전에서 다시
실행하면 같은 결과가 나온다. 보고한 값은 RTX 5080(sm_120)과 torch 2.14.1(CUDA 13.0 빌드)에서 얻은 값이다. Chronos-2
모델은 학습 전에 임베딩 주성분을 BLAS로 구한다. 주성분의 끝자리가 BLAS 스레드 수에 따라 달라지므로, 보고한 값은
`OMP_NUM_THREADS=1`에서 얻은 값이다. 테스트는 운전 수, 기준 변형률 규칙, 손상도 계산, 278 kg의 정역학 직선과 학습 하중
대비 위치, 하중 제외 손상비와 두 운전을 제외한 손상비, 보정 운전량, 같은 자세 힘 비, 정역학 헤드가 압력 크기의 1차식이라는
성질, 표의 관문 판정과 순위 상관을 검증한다.

## 데이터, 라이선스, 출처

PATU655Stress는 LUT University의 PATU 655 유압 임업용 크레인에서 측정한 데이터이며, 데이터 논문은 Saeed, Zhidchenko and
Handroos, *Data in Brief* 66:112848 (2026)이다. 그림에서 크레인을 그리는 핀 위치는 Khadim이 공개한 이 크레인의 모델을
따른다([SLIDE-EstimatingStructuralDeflection](https://github.com/qkhadim22/SLIDE-EstimatingStructuralDeflection)
@974f0fd). 리프트 실린더의 내경 100 mm와 로드 지름 56 mm는 Komarov, Zhidchenko and Handroos, SICFP'25의 표 1을 따른다.

코드는 MIT 라이선스로 배포한다(`LICENSE`). PATU655Stress 데이터는 원 출처에서 CC BY 4.0으로 배포하며, 이 저장소에는
포함하지 않는다.
