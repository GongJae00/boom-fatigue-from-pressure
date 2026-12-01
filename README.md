<div align="center">

<h2>유압 크레인 붐의 피로 손상 추정:<br>
정역학적 출력 구조화를 통한 신경망의 고하중 외삽<br><br>
Fatigue Damage Estimation of Hydraulic Crane Booms:<br>
Neural Network Extrapolation to Heavy Payloads<br>
via a Statics-Based Output Structure</h2>

조영재 (YoungJae Cho)<sup>1</sup> · 김대열 (DaeYeol Kim)<sup>2,&#42;</sup><br>
<sup>1</sup>울산대학교 전기전자컴퓨터공학부 · <sup>2</sup>울산대학교 ICT융합학부 · <sup>&#42;</sup>교신저자

『드라이브·컨트롤』(Journal of Drive and Control) 제23권 제4호, 2026년 12월

</div>

## 연구 개요

유압 크레인 붐의 피로 손상도는 변형률에서 구하지만, 현장 장비의 변형률 게이지는 자주 고장 나거나 떨어진다. 본
연구에서는 상시 계측할 수 있는 실린더 압력과 붐 경사각으로 변형률을 추정하고, 레인플로 계수법과 Miner 법칙으로
손상도를 구한다. 게이지를 대신하는 신경망은 피로가 집중되는 고하중까지 외삽해야 하지만, 학습 범위 밖에서 신경망의
출력이 압력에 맞게 커진다는 보장은 없다. 이에 정역학 모델, 시퀀스 모델의 직접 출력, 정역학 헤드라는 세 출력 구조로
보정이나 학습에 쓰지 않은 보류 하중의 누적 손상도를 추정해 비교하고, 보정에 필요한 운전량을 구한다. 평가는 추정
손상도의 합을 측정 손상도의 합으로 나눈 손상비로 하며, S–N 선도의 기울기 m은 3과 5로 둔다.

데이터는 공개 PATU655Stress의 선회 없는 운전 108회이고, 하중은 95, 148, 180, 278 kg이다. 계단 운전은 리프트 밸브
지령을 계단형으로 바꾸고, 궤적 운전은 작동기를 연속으로 움직인다. 입력은 리프트·지브 실린더 네 챔버의 압력과 두
붐의 경사각이다.

<br>

<p align="center"><img src="figures/overview.png" width="100%" alt="PATU655 크레인과 센서 위치, 그리고 정역학 모델, 직접 출력, 정역학 헤드의 세 가지 변형률 추정"><br>
<b>Fig. 1</b> 크레인 센서와 변형률 추정기</p>

<br>

1. **정역학 모델:** 고정 자세에서는 정적 평형에 따라 붐 변형률이 실린더 압력의 1차식이다. 이 모델로 보류 하중의 누적
   손상도를 추정해 운전 종류별로 합한 손상비는 0.92–1.05이다. 보정에 쓴 하중 범위 안에서는 총 시간 중앙값이 약 95분인
   운전 20회로 보정하면 충분하며, 이 운전량은 사후 분석 결과이다.
2. **직접 출력:** 시퀀스 모델 다섯 개(LSTM, ReLU TCN, Transformer, LTI SSM, Mamba-2)의 직접 출력은 보류 하중이 95 kg이나
   180 kg일 때 변형률을 정역학 모델만큼 정확히 추정하지만, 278 kg일 때는 m = 5 손상비가 0.47–0.75에 그친다. 같은 학습
   운전으로 보정한 정역학 모델은 0.95–0.96이다. 이 과소 추정의 일부는 압력이 높아져도 출력이 정역학 모델만큼 커지지
   않는 낮은 손상 이득 때문이다.
3. **정역학 헤드:** Deep Lagrangian Network가 자세만 입력받는 신경망의 출력인 관성 행렬에 가속도를 곱해 더 빠른
   운동까지 외삽하듯, 정역학 헤드는 압력 크기를 입력받지 않는 신경망이 출력한 계수에 압력을 곱하고 자세 항을
   더한다(Fig. 1(b)). 압력 크기가 신경망을 거치지 않으므로 학습에 없던 큰 하중에서도 변형률이 압력에 따라 선형으로
   커진다. 10,000 단계 학습에서 다섯 모델 모두 278 kg의 m = 5 손상비가 세 시드에 걸쳐 0.86–1.06으로 허용 구간
   [0.85, 1.15]에 든다. 허용 구간은 LSTM과 Transformer 헤드의 결과를 본 뒤 나머지 세 헤드를 학습하기 전에 정한 것이다.
4. **대조 시험:** 10,000 단계 학습에서는 계수를 출력하는 신경망이 압력 크기를 입력받지 않아야 헤드가 모든 시드에서
   278 kg까지 외삽한다. 같은 헤드의 신경망에 네 챔버의 압력값도 입력하면 Transformer 헤드의 m = 5 손상비가 0.61–0.71에
   그친다. 사후 분석에서 다섯 모델의 두 헤드를 다섯 시드씩 학습하면, m = 5 손상비가 허용 구간에 드는 학습은 정역학
   헤드가 25회 모두, 압력값도 입력한 헤드가 4회이다.
5. **한계:** 붐 진동이 큰 180 kg의 6번 운전에서는 LSTM 헤드를 제외한 네 헤드가 손상도를 2.5배 이상 과대 추정한다. 이
   결과는 크레인 한 대의 선회 없는 실험실 운전과, m = 5 손상도의 85 %가 두 운전에 집중된 고하중 278 kg 하나에
   기초한다.

## 계산 흐름

폴더는 원고의 전개 순서를 따르며, 각 폴더의 스크립트는 결과를 `results/<폴더>/`에 CSV로 저장한다. 학습한
시퀀스 모델은 `SEQUENCE_MODELS_DIR`에 둔다.

```mermaid
flowchart LR
  data["data/<br>2.1절 운전과 측정 변형률"] --> damage["damage/<br>2.2–2.3절 손상도와 손상비"]
  data --> statics["statics/<br>3장 정역학 모델"]
  damage --> statics
  data --> sequence["sequence/<br>4–5장 직접 출력과 정역학 헤드"]
  damage --> sequence
  statics --> sequence
```

| 원고 | 코드 | 결과 파일의 이름 |
|---|---|---|
| 보류 하중, 6번 운전 | `data/study.py` | `fold`, `run6_*` |
| 측정 변형률 | `data/reference.py` | |
| 손상도와 손상비(식 (1)) | `damage/miner.py`, `damage/ratio.py` | `D_pred`(추정 손상도) |
| 정역학 모델(식 (2)) | `statics/model.py` | `M0` |
| 보정 운전량의 판정 기준 | `statics/calibration.py` | |
| 시퀀스 모델의 신경망 | `sequence/networks.py` | |
| 직접 출력, 정역학 헤드(식 (3)) | `sequence/models.py`의 `Direct`, `StaticsHead` | `*_bounded_head`, `lstm_head` |
| 네 챔버의 압력값도 입력한 헤드 | `sequence/models.py`의 `MagnitudeHead` | `*_magnitude_head` |
| 허용 구간 | `sequence/score.py` | |
| 손상 이득 d<sub>5</sub> | `sequence/scaling.py` | `damage_gain_m5` |

`data/runs.py`는 경사각의 스파이크를 제거한 뒤 차단 주파수 2 Hz의 2차 Butterworth 영위상 저역 통과 필터로 거른다. 이
필터는 6번 운전에서 정역학 모델의 과대 추정 원인을 조사하며 정한 것이다. 차단 주파수를 바꾸거나 필터를 뺀 결과는
`statics/cutoff.py`(1–5 Hz와 필터 없음)와 `sequence/cutoff.py`(1 Hz와 필터 없음, 278 kg과 180 kg 보류)가 낸다. LSTM 헤드를 뺀 네 헤드는 계수를 tanh로
제한하며, 결과 파일에서는 `*_bounded_head`로 적는다. 결과 파일의 열 값은 다음과 같다.

- `in_range_gate`: 보류 하중 95 kg과 180 kg에서 리프트 붐 R²의 시드 중앙값이 정역학 모델보다 0.02 넘게 낮지 않다는
  조건이다.
- `all_m5_training_supply`: 278 kg 계단 운전 가운데 공급 압력이 학습 계단 운전에도 쓴 90 bar인 18회의 m = 5
  손상비이며, Table 2와 Table 3의 90 bar 열이다.
- `others_ratio_stored`: 6번 운전을 뺀 180 kg 손상비이다.

## 그림과 표

`figures.paper` 열은 `python -m figures.paper`에 넘기는 이름이자 `paper/figs/`, `paper/tables/`의 출력 파일
이름이다. 인자 없이 실행하면 모두 만든다. 결과 파일 경로는 `results/` 기준이다.

| 원고 | `figures.paper` | 읽는 결과 |
|---|---|---|
| Fig. 1 | `overview` | 없음 |
| Fig. 2 | `validation` | `statics/ratio.csv`, `statics/ratio_payload.csv`, `statics/fresh_draws_summary.csv` |
| Fig. 3 | `head_effect` | `sequence/ratio.csv`, `sequence/scaling.csv` |
| Table 1 | `table1` | `statics/run_damage.csv`, `data/force_ratio.csv` |
| Table 2 | `table2` | `sequence/table_backbones.csv`, `sequence/ratio.csv`, `sequence/scaling.csv` |
| Table 3 | `table3` | `sequence/ratio.csv`, `sequence/scaling.csv` |

Table 2와 Table 3의 90 bar 열과 278 kg 변형률 R² 열은 사후 분석이다.

## 재현

`results/`에는 원고 수치를 담은 결과 파일이 들어 있으므로, `uv sync` 뒤 마지막 명령은 데이터 없이도 그림과 표를 다시
만든다. 계산 전체를 다시 하려면 PATU655Stress를 [doi:10.17632/rn5j42rpyr.1](https://doi.org/10.17632/rn5j42rpyr.1)에서
내려받아 CSV 파일을 `raw/` 폴더에 모으고, 그 상위 폴더를 `PATU655_DIR`로 지정한다. `sequence.train`은 이미 있는 모델을
다시 학습하지 않으므로, 처음부터 실행할 때는 `SEQUENCE_MODELS_DIR`에 빈 폴더를 지정한다. 모든 명령은 저장소 최상위
폴더에서 실행하며, 주석은 그 결과를 쓰는 원고의 절과 그림·표이다.

```sh
uv sync
export PATU655_DIR=/path/to/PATU655Stress
export SEQUENCE_MODELS_DIR=/path/to/models OMP_NUM_THREADS=1

uv run python -m data.force_ratio                # 2.1절, Table 1
uv run python -m data.angle_spectrum             # 2.1절, 5.3절
uv run python -m damage.share                    # 2.3절, 5.3절
uv run python -m damage.boom_mode                # 2.3절
uv run python -m statics.lines                   # 3.1절
uv run python -m statics.validation              # 3.2절, Fig. 2(a), Table 1
uv run python -m statics.calibration             # 3.3절
uv run python -m statics.fresh_draws             # 3.3절, Fig. 2(b)
uv run python -m statics.sensors                 # 3.3절
uv run python -m statics.cutoff                  # 3.2절

uv run python -m sequence.train                  # GPU
uv run python -m sequence.score                  # 4.2절, 5.2절, Table 2–3, Fig. 3
uv run python -m sequence.scaling --with-run6    # 4.3절, 처음 고른 12회
uv run python -m sequence.scaling                # 4.3절, 다시 고른 12회(사후 분석), Fig. 3(b)
uv run python -m sequence.table                  # Table 2
uv run python -m sequence.composition            # 5.2절
uv run python -m sequence.head_coefficients      # GPU, 5.3절
uv run python -m sequence.sensitivity train      # GPU
uv run python -m sequence.sensitivity score      # 4.2절, 5.2절
uv run python -m sequence.cutoff train           # GPU
uv run python -m sequence.cutoff score           # 5.2절, 5.3절
uv run python -m sequence.seed_check train       # GPU
uv run python -m sequence.seed_check score       # 5.2절(사후 분석)

uv run pytest
uv run python -m figures.paper
```

손상 이득은 학습에 쓴 180 kg 운전 12회에서 구한다. 처음 고른 12회는 6번 운전이 손상도의 절반가량을 차지하므로 사후
분석으로 6번 운전을 빼고 다시 고른다. 4.3절의 손상 이득 부족분 1 − d<sub>5</sub>(1.3)은 다시 고른 12회로는 직접 출력의
278 kg 리프트 붐 손상비가 정역학 모델에 못 미치는 부분의 60–77 %이고, 처음 고른 12회로는
34–71 %이다(`sequence/scaling_deficit.csv`).

정역학 모델 스크립트는 할당된 CPU마다 프로세스를 하나씩 쓰며, BLAS 스레드가 하나이면 반복 실행해도 출력이 바이트
단위로 같다. 시퀀스 모델은 CUDA GPU에서 결정론적 커널과 float32로 학습하며, 보고한 값은 RTX 5080(sm_120)과
torch 2.14.1(CUDA 13.0 빌드)의 결과이다.

## 데이터, 라이선스, 출처

코드는 MIT 라이선스로 배포한다(`LICENSE`). PATU655Stress 데이터는 원 출처가
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 배포하며, 이 저장소에는 포함하지 않는다.

- PATU655Stress: LUT 대학교의 PATU655 임업용 유압 크레인 측정 데이터. Saeed, Zhidchenko, Handroos, *Data in Brief*
  66:112848, 2026.
- 그림의 크레인 핀 위치: Khadim이 공개한 저장소
  [SLIDE-EstimatingStructuralDeflection](https://github.com/qkhadim22/SLIDE-EstimatingStructuralDeflection) @974f0fd.
- 리프트 실린더의 내경 100 mm와 로드 지름 56 mm: Komarov, Zhidchenko, Handroos, SICFP'25의 표 1.

시퀀스 모델과 정역학 헤드는 저장소의 PyTorch 구현이다.
