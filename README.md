# Lv.3 PCT 학습 — 실행 가이드 (사람이 직접 돌리는 용)

CJ 랜덤 팔레타이징 챌린지용으로 **이미 개조 완료된** PCT(3D 빈패킹 강화학습) 코드입니다.
**할 일은 딱 하나 — GPU에서 학습을 돌려서 나온 모델 파일(`.pt`)을 메인팀에 보내는 것.**
ONNX 변환·제출은 메인팀이 합니다. 여기서는 **학습만** 하면 됩니다.

> ★ 이 버전은 **gym 의존성을 제거**했습니다. 당신 노트북엔 필요한 패키지(torch, numpy,
> tensorboardX, cloudpickle)가 **이미 다 깔려 있으니** 추가 설치 거의 없이 바로 돌아갑니다.
>
> ★★ **학습 결함 수정(중요)**: 원 PCT 코드에 **탐험(entropy) 항이 빠져 있어** 정책이 적재율
> ~0.54에서 조기 정체했습니다. 이번 버전에 entropy 보너스를 복구(기본 `--entropy-coef 0.01`,
> `--critic-loss-coef 0.5`)했으니, **이 폴더로 새로 받아 재학습**하세요. 같은 명령이면 자동 적용됩니다.
>
> ★★★ **NaN 크래시 수정(2026-06-24)**: `attention_model.py`의 `assert isnan` 에서 학습이
> 죽던 문제 수정. 원인은 density 입력 피처가 원본 PCT(0~1)보다 **최대 1147배 컸던 것**(setting 3에서
> mass/부피를 그대로 사용). `bin3D.py`에서 density를 [0,1]로 정규화(안정성 판정은 무게중심 기반이라
> 결과 불변), `attention_model.py`에 수치 안전망 추가. **반드시 이 폴더로 새로 받아 처음부터 재학습**하세요
> — 입력 스케일이 바뀌어서 **예전 `.pt` 체크포인트를 이어받으면(`--load-model`) 안 됩니다.**

---

## 0. 준비물
- **NVIDIA GPU** (RTX). CUDA 드라이버 + GPU판 torch (이미 `torch 2.7.1+cu118` 있으면 OK).
- **Python 3.9 ~ 3.12** (지금 쓰는 환경 그대로).

---

## 1. 폴더 들어가서 (필요시) 패키지 확인

```bash
cd lv3_pct
pip install -r requirements.txt   # 이미 다 있으면 아무것도 안 깔림
```

GPU 인식 확인:
```bash
python -c "import torch; print('GPU 인식:', torch.cuda.is_available())"
# True 떠야 정상.
```

> gym 은 **안 깔아도 됩니다** (코드에서 제거함). 혹시 예전에 깔았어도 안 씁니다.

---

## 2. 먼저 동작 점검 (30초, GPU 불필요)

```bash
python our_env_headroom.py 3 7000
```
**적재율 55~62%** 나오면 코드 정상. (학습 전 기본 휴리스틱 점수)

---

## 3. 학습 실행  ← 이 파일을 돌립니다: `main.py`

한 줄로 복사해서 실행 (윈도우 PowerShell/터미널 그대로):
```bash
python main.py --continuous --setting 3 --sample-from-distribution --sample-left-bound 0.13 --sample-right-bound 0.32 --lnes EMS --internal-node-holder 200 --leaf-node-holder 100 --num-processes 16 --seed 4
```

- 실행하면 **실험 이름을 물어봅니다** → 아무거나 입력 (예: `cj_v1`) 후 엔터.
- 화면에 `Updates ... reward ... mean space ratio ...` 가 올라가면 학습 중인 겁니다.
- 그냥 켜두면 됩니다. 멈추려면 `Ctrl + C`.

### 건드릴 만한 옵션
| 옵션 | 뜻 | 조정 |
|---|---|---|
| `--num-processes 16` | 동시에 돌리는 환경 수 | GPU 여유 있으면 **64까지(논문 권장)** 올리면 샘플 다양성↑ → 더 잘 수렴 |
| `--entropy-coef 0.01` | 탐험 보너스 | 정체 풀리는 핵심. 그래도 막히면 0.02 시도 |
| `--seed 4` | 랜덤 시드 | 결과 안 좋으면 다른 숫자 |
| `--setting 3` | **안정성 강제** | **절대 바꾸지 말 것** (2로 바꾸면 무너지는 적재 허용 → 실격) |

---

## 4. 학습 잘 되는지 보기

다른 터미널에서:
```bash
cd lv3_pct
tensorboard --logdir logs/runs
```
→ 뜨는 주소 열고 **`space ratio`(적재율) 그래프가 0.6 → 0.8 쪽으로 오르는지** 확인.
(현재 1위 100점 초과 = 적재율 약 80%. 그래서 0.8이 목표.)

- 체크포인트(`.pt`)는 `logs/experiment/<실험이름-시각>/` 에 자동 저장.
- 그래프가 평평해지면(보통 수 시간~하루) 충분.

---

## 5. 끝나면 메인팀에 보낼 것
1. 적재율 제일 높았던 시점의 **`.pt` 파일** (`logs/experiment/...` 안)
2. 텐서보드 **적재율 그래프 캡처**
3. 위 명령에서 **바꾼 옵션이 있으면 그 명령 그대로**

→ 메인팀이 ONNX로 변환해서 제출에 넣습니다.

---

## ⚠️ 조심할 것 (꼭)
1. **`--setting 3` 유지** — "안 무너지게" 강제하는 핵심. 끄면 점수 0 위험.
2. **GPU 확인** — `torch.cuda.is_available()` 가 `True`. False면 GPU판 torch 재설치.
3. **박스 분포·팔레트 크기는 이미 우리 챌린지에 맞춰짐** — `givenData.py`나 박스 생성 코드 건드리지 말 것.
4. **초반엔 적재율이 0.5대에 머물 수 있음 — 정상.** 시간 지나면 오릅니다.

---

## 막히면
| 증상 | 해결 |
|---|---|
| `torch.cuda.is_available()` False | GPU판 torch 재설치: `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| `No module named tensorboardX/cloudpickle` | `pip install -r requirements.txt` |
| 학습이 너무 느림 | torch가 CPU판임. GPU판 재설치 + `--num-processes` 올리기 |
| 워커가 죽거나 멈춤 | 에러 **맨 아래 빨간 줄 몇 개**를 그대로 메인팀에 보내주세요 |

> 참고: 예전 numpy(`np.float`)·gym·윈도우 멀티프로세싱 문제는 **코드에서 이미 다 수정**했습니다.

---

## 이 폴더 파일 안내
- `main.py` — **학습 실행** (이거 돌림)
- `our_env_headroom.py` — 동작 점검용
- `givenData.py`, `pct_envs/`, `gym_min.py` — 우리 챌린지에 맞춘 환경 (건드리지 말 것)
- `requirements.txt` — 패키지 목록
