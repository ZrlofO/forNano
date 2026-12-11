# forNano: ZipDepth / SpatialDist 추론 및 FPS 측정

거실 사진 [example.jpg](example.jpg) 한 장으로 상대 역깊이를 저장하고, ZipDepth 논문 Table 6의
**PyTorch fused FP32** 조건을 따라 forward FPS를 측정한다. 영상 업로드 데모는 [demo/](demo/README.md)에 별도로 있다.

## 1. Jetson에서 실행 및 증거 제출

제출 번들을 풀거나 저장소를 받은 뒤 `forNano` 폴더에서 실행한다. 아래 예시는 GPU용이다.

```sh
# tar.gz로 받은 경우
tar -xzf forNano-table6.tar.gz
cd forNano

tr -d '\0' < /proc/device-tree/model; echo
head -1 /etc/nv_tegra_release
python3 -c 'import torch, numpy, cv2; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

# 대표 압축 모델 1개: 실제 보드에서만 제출용 로그를 생성한다.
python3 run.py --model spatialdist_3.4M --image example.jpg --device cuda --require-jetson --runtime nano --warmup 20 --runs 200 --out evidence-sd34

# 같은 보드에서 Base 포함 5개를 순차 비교한다.
python3 run.py --model all --image example.jpg --device cuda --require-jetson --runtime nano --warmup 20 --runs 200 --out evidence-all
```

**제출:** [run.py](run.py)가 출력하는 **`evidence-sd34/jetson_run_log.txt`와
`evidence-sd34/spatialdist_3.4M.png`를 함께 제출**한다. 5개를 제출하면 로그와 각 PNG를 함께 제출한다.
로그에는 실행 명령, 작업 폴더, 실제 보드·CPU/GPU·런타임, 모델 파일명과 SHA256, 예측 범위, FPS, 출력 경로가 들어간다.
`*.npy`는 시각화 전의 384×384 FP32 상대 역깊이(클수록 가까움, 미터 아님), PNG는 이미지별 min/max 시각화다.
`benchmark.csv`는 요약, 모델별 JSON은 **200개 원본 시간(ms)**을 포함한다. 이전 증거를 보존하기 위해 출력 폴더는 비어 있어야 한다.

* **원본 Jetson Nano:** JetPack 4.6.x, Python 3.6, 이에 맞는 NVIDIA aarch64 CUDA PyTorch
  (예: 1.10), NumPy, OpenCV 4가 필요하다. 이미지 추론에는 Streamlit/FFmpeg가 필요 없다.
* **Jetson Orin Nano / Orin Nano Super:** 같은 코드·가중치를 사용하되 보드의 JetPack 5/6 및
  Python ABI에 맞는 [NVIDIA PyTorch 배포본](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)을 사용한다.
  원본 Nano용 wheel을 복사하지 않는다. `SUB`라는 명칭만으로 보드나 JetPack을 단정할 수 없다.
* CUDA가 없으면 조용히 CPU로 대체하지 않는다. CPU 제출이 허용되면 위 명령에서 `--device cpu`를
  명시하고 다른 `--out`을 쓴다. 장치 트리가 노출되지 않는 컨테이너에서는 호스트에서 실행하거나 운영자에게
  장치 트리 노출을 요청한다. PC에서 `--require-jetson` 없이 실행하면 결과는 `host_run_log.txt`이지 Jetson 증거가 아니다.

## 2. 모델 파일과 변환

아래 **5개만** [models/](models/)에 포함되어 있다. 추가 다운로드, teacher, ONNX 변환, TensorRT 엔진 빌드는 필요 없다.
NPZ는 pickle 없는 NumPy 배열로, 원래 FP32 가중치와 정수 버퍼를 그대로 보관한다. 압축은 양자화가 아니라
**실제 S3/S4 채널 수를 줄인 것**이다. 실행 시 패키지 해시와 PyTorch 키·형상을 검사한다.

| `--model` | 파일 | S3/S4 | 파라미터 |
|---|---|---:|---:|
| `base` | `models/base.npz` | 192/384 | 6,143,710 |
| `spatialdist_4.5M` | `models/spatialdist_4.5M.npz` | 168/316 | 4,516,210 |
| `spatialdist_3.4M` | `models/spatialdist_3.4M.npz` | 144/272 | 3,440,930 |
| `spatialdist_2.5M` | `models/spatialdist_2.5M.npz` | 120/224 | 2,482,784 |
| `spatialdist_1.5M` | `models/spatialdist_1.5M.npz` | 96/148 | 1,489,912 |

`base`는 [공식 ZipDepth](https://github.com/fabiotosi92/ZipDepth) 배포본이며 우리 KD 학습 부모와는 다르다.
나머지는 S1/S2와 디코더 폭을 유지한 SpatialDist + KD 5,000스텝 최종 가중치다.
파라미터는 인코더 재파라미터화 후, 런타임의 추가 Conv–BN folding 전 기준이다.
원본 파일 및 해시는 [manifest.json](manifest.json), 라이선스는 [LICENSE.ZipDepth](LICENSE.ZipDepth)를 참조한다.

### 압축 명령: 고정 마스크로 구조적 pruning 재실행

```sh
python3 compress.py --model spatialdist_3.4M --out work/sd34-cut.npz
python3 run.py --model spatialdist_3.4M --weights work/sd34-cut.npz --device cuda --out work/cut-benchmark
```

[compress.py](compress.py)는 [학습 때 선택한 채널 인덱스](tools/channel_masks.json)를 번들의 공식 Base에 적용한다.
그룹 합성곱, SPPF, cross-scale, 디코더 입력까지 실제로 슬라이싱한다. 이 명령은 **pruning 직후** 모델을 만들며
마스크를 새로 학습하거나 KD를 실행하지 않는다. 제출·성능 비교에는 `--weights`를 생략해 **포함된 KD 최종본**을 쓴다.
이미 원본 연구 체크포인트가 있는 경우에만, 워크스테이션(Python 3.11+, PyTorch 2.x)에서 패키지를 재생성할 수 있다:

```sh
python3 tools/export_checkpoints.py --project /path/to/SuperDepth
```

## 3. FPS 벤치마크 해석

입력 한 장을 RGB 384×384로 리사이즈한다. 배치 1, NCHW, FP32 eager, TF32 off, 인코더 branch fusion 및
ZipDepth 벤치마크와 같은 연속 Conv–BN folding을 적용한다. **20회 워밍업 후 200회 각각** CUDA event로
forward를 재고 동기화한다(CPU는 `perf_counter`). 이상치 제거 없이 **FPS = 1000 / median latency(ms)**.
모델 로드, 이미지 처리, CPU↔GPU 전송, 시각화와 저장은 제외한다. 보드의 전력 모드와 냉각 조건도 함께 기록하는 것을 권장한다.
TensorRT FP16 등 논문의 `FPS (Opt.)` 열은 이 FP32 결과와 다르다.

**참고용 실측 — RTX 4090, PyTorch 2.11.0+cu128, CUDA 12.8. Jetson 수치가 아니다.**
아래 표와 실행 경로 A/B 측정은 예시 이미지 교체 전의 의자 사진을 사용했다. [측정 CSV](benchmarks/rtx4090.csv):

| 모델 | 중앙값 ms | FPS |
|---|---:|---:|
| ZipDepth Base | 2.9225 | 342.17 |
| SpatialDist 4.516M | 2.9225 | 342.17 |
| SpatialDist 3.441M | 2.9460 | 339.44 |
| SpatialDist 2.483M | 3.0341 | 329.59 |
| SpatialDist 1.490M | 2.9430 | 339.79 |

### 원본 Jetson Nano: 같은 가중치로 두 실행 경로 비교

`--runtime table6`(CLI 기본값)은 기존 비교 경로다. `--runtime nano`는 동일한 NPZ를 먼저 엄격히 로드한 뒤
**FP32 실행 그래프만** 바꾼다. 재학습·양자화·패딩·추가 pruning·TensorRT 빌드는 없다.

* 디코더 4단의 저해상도 1×1 projection을 bilinear 확대 **전**에 수행한다. 합산 뒤 BN의 스케일은 양쪽에,
  오프셋은 한쪽에만 접는다. Cross-scale 하향 분기는 평균 풀링 뒤 작은 격자에서 1×1 합성곱을 수행한다.
* 나머지 직접 연결 Conv–BN을 접고, S2의 두 depthwise 분기(3×3, dilation 1·2)·BN·잔차를 하나의
  5×5 depthwise 커널로 합친다. 출력 head·학습된 upsampling은 교체하지 않는다. FP32 반올림까지 비트 단위로 같지는 않다.
* 원본 Nano의 Maxwell GPU에는 **Tensor Core가 없다**. 3.441M의 S3/S4는 이미 144/272(모두 16의 배수)다.
  316이나 148을 임의로 줄이면 다른 모델이 된다. 고정 KD 체크포인트를 보존하므로 채널을 다시 자르지 않는다.

같은 보드·전력 모드·온도에서 아래 두 실행을 비교한다. Nano 자체 속도는 이 보드의 CSV로 보고한다.

```sh
for mode in table6 nano; do
  python3 run.py --model all --image example.jpg --device cuda --require-jetson \
    --runtime "$mode" --warmup 20 --runs 200 --breakdown --out "evidence-ab-$mode"
done
```

`--breakdown`은 **200회 FPS 측정이 끝난 뒤** 20회 더 실행해 stem/S1/S2, S3/S4, SPPF/cross-scale,
decoder fusion, depth head의 중앙값(ms)을 로그 및 각 JSON의 `stage_median_ms`에 기록한다. 구간 hook이
본 측정에는 없으며, 구간별 중앙값의 합은 전체 중앙값이 아니다. 메모리 대역폭 병목을 이 시간만으로 확정할 수는 없다.
필요하면 별도 터미널에서 `tegrastats --interval 500`으로 GR3D/EMC·온도·RAM을 확인한다.

`--cudnn-search`를 추가하면 고정 크기에서 cuDNN이 워밍업 중 커널을 탐색한다. 2/4GB Nano에서는
추가 workspace나 초기 지연이 클 수 있어 기본은 끈다. 실험하려면 같은 조건의 별도 빈 출력 폴더를 쓰고,
메모리 부족 시 이 옵션 없이 실행한다. 보드 클럭이나 전력 모드는 프로그램이 변경하지 않는다.

[같은 세션의 RTX 4090 A/B 실측](benchmarks/rtx4090-runtime-ab.csv)에서 3.441M은
**2.937 → 2.532 ms (340.50 → 394.89 FPS)**였다. 이는 같은 가중치에서 그래프를 바꾼 효과이며
Jetson 결과나 pruning 자체의 가속률이 아니다. [최적화 경로의 공식 NYUv2 결과](benchmarks/nyu654-nano.csv)는
5개 모델 모두 기존 경로와 세 지표 차이가 분율 기준 0.000001 미만이었다.

## 4. 정확도 벤치마크 (선택, 워크스테이션)

FPS와 달리 기존 정확도 실험은 **384×288**, NYUv2 공식 테스트 654장/215개 방을 사용한다.
Python 3.11+, PyTorch, NumPy 1.20+, OpenCV, `h5py`, `scipy`, `Pillow>=9.1` 환경에서:

```sh
mkdir -p work/nyu
curl -fL https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat -o work/nyu/labeled.mat
curl -fL https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat -o work/nyu/splits.mat
python3 tools/eval_nyu.py --labeled work/nyu/labeled.mat --split work/nyu/splits.mat --device cuda --out work/nyu654.csv
python3 tools/eval_nyu.py --labeled work/nyu/labeled.mat --split work/nyu/splits.mat --device cuda --runtime nano --out work/nyu654-nano.csv
```

저자 배포 파일 해시를 확인한 뒤, 5개 모델에 같은 GT·crop·깊이 범위(0.5–10m)를 적용한다.
방별 동일 가중치로 local GT flip ↓, 프레임별 역깊이 정렬 AbsRel ↓, 최근접 20% qIoU ↑를 집계한다.
CSV 지표는 분율이며, 미터 단위 무정렬 리더보드 점수가 아니다. [배포본 검증 결과](benchmarks/nyu654.csv).

예시 거실 사진은 [사용자가 지정한 Magicbricks 인테리어 이미지](https://img.staticmb.com/mbimages/interiorDesignerCMS/decorPartner/377/projectImage/simple-living-room-interior-design-07.jpg.webp)를 원 해상도로 JPEG 변환한 것이다. 모델 코드 라이선스와 별개이므로 공개 배포 전 이미지 이용 권한을 확인한다.
