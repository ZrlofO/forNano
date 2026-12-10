# Jetson Nano: ZipDepth / D-Q

## SuperDepth 영상 변환 (96/160, 120/216)

### Streamlit: Nano에서 업로드, 측정, 동기 재생

JetPack 4.x / Python 3.6의 **Nano에서** 아래를 실행한다. 기존 NVIDIA PyTorch,
NumPy, OpenCV를 그대로 사용한다. FFmpeg는 `libx264` 인코더가 필요하다.

```sh
sudo apt install ffmpeg
python3 -m pip install --user 'pip==21.3.1'  # Python 3.6용 manylinux2014 wheel 지원
python3 -m pip install --user -r requirements-nano-ui.txt
python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --server.maxUploadSize 50 --browser.gatherUsageStats false
```

같은 신뢰할 수 있는 LAN의 브라우저에서 `http://<Nano-IP>:8501`을 연다. 별도 인증이
없으므로 인터넷에 공개하지 않는다. **SuperDepth (96/160)**(기본값), **SuperDepth (120/216)**, **ZipDepth Base (원본)**,
또는 각 모델의 **NPU형**을 선택한 뒤 MP4/MOV/MKV를 업로드하고 **Depth 예측**을 누른다.
여섯 가중치 모두 저장소에 포함된다.
파일 디코딩, 모델 실행, 결과 인코딩은 Nano에서만 수행한다. 브라우저는 업로드와
완성된 영상 재생만 담당한다. 원본과 depth를 프레임마다 좌우로 붙인 H.264 영상이라
하나의 재생 바로 같은 프레임을 탐색한다. 양쪽 모두 모델 입력 크기인 384×288로
표시되며 무음이다. VFR 입력은 평균 FPS로 재생한다. 임시 입력·출력은 처리 후 삭제한다.

측정은 FP32, 배치 1이다. 첫 프레임으로 5회 warm-up 후 모든 입력 프레임을 한 번씩
측정한다. CUDA 이벤트를 **GPU 입력 → 모델 forward → GPU depth 텐서** 양끝에 기록한다.
FPS는 `1000 × 프레임 수 / forward 시간 합(ms)`이며 평균 및 P95 latency를 함께 표시한다.
업로드, 디코딩, 리사이즈, 텐서 변환, CPU↔GPU 복사, 시각화, 인코딩, 브라우저 재생은
측정에서 제외한다. 다른 업로드와 동시에 추론하지 않으며, 보드·CUDA 확인 실패 시
CPU나 외부 서버로 대체하지 않는다.

### 터미널에서 depth 영상만 저장

`superdepth`는 96/160 인코더, 전체 폭 디코더, RoSAM stage 2 최종 가중치다.
아래 JetPack/PyTorch 환경에 `ffmpeg`와 `ffprobe`도 필요하다
(Ubuntu: `sudo apt install ffmpeg`). 추가 모델 다운로드는 필요 없다.

```sh
python3 video.py 'https://example.org/input.mp4' -o depth.mp4
python3 video.py /path/to/local.mp4 -o local-depth.mp4
python3 video.py /path/to/local.mp4 --model base -o base-depth.mp4
python3 video.py /path/to/local.mp4 --model superdepth_npu -o npu-depth.mp4
python3 video.py /path/to/local.mp4 --model superdepth_120_216 -o depth120.mp4
python3 video.py /path/to/local.mp4 --model superdepth_120_216_npu -o depth120-npu.mp4
```

`base_npu`는 공식 ZipDepth NPU 체크포인트를 encoder fusion한 버전이다. `superdepth_npu`는
96/160의 encoder·decoder 특징을 유지하고 공식 NPU형 업샘플러로 교체한 뒤, 원래
SuperDepth 출력을 따라가도록 최종 depth head와 업샘플러만 학습했다. 같은 BTS 검증
512장에서 원본 → NPU형의 AbsRel은 0.10177 → 0.10223, qIoU는 0.65460 → 0.65336,
teacher 경계 순서 일치율은 94.31% → 92.94%였다.

120/216 NPU형은 120/216 GPU형을 teacher로 같은 방식으로 별도 학습했다. 같은 검증 512장에서
120/216 GPU형 → NPU형의 AbsRel은 0.09110 → 0.09165, qIoU는 0.68809 → 0.68625였다.

NPU형은 `unfold` 대신 nearest/bilinear 보간을 학습된 gate로 혼합하는 **모델 구조**이지
NPU 실행 엔진이 아니다. Jetson Nano에는 내장 NPU/DLA가 없으며 앱은 모든 모델을 CUDA로 측정한다.
실제 NPU에서는 해당 칩의 런타임으로 변환하고, CPU fallback 여부와 동일 정밀도·입력에서의
latency를 확인해야 한다. 속도 향상은 보장하지 않는다.

첫 인자는 FFmpeg가 열 수 있는 **영상 직접 링크** 또는 파일 경로다. YouTube 같은
웹페이지 주소는 직접 링크가 아니므로, 다운로드 권한이 있는 영상을 먼저 파일로
받아 두 번째 방식으로 실행한다. 기본 장치는 CUDA이며 점검용 `--device cpu`도 지원한다.
한 프레임씩 처리하고 384×288 무음 MP4를 저장한다. Streamlit과 CLI 모두 상대 역깊이를
Viridis로 표시한다(먼 곳은 보라색, 가까운 곳은 노란색). 각 프레임을 따로 정규화하므로 색은 절대 거리를 뜻하지 않는다.
가변 FPS 입력은 평균 FPS의 고정 FPS로 저장한다. 기존 출력 파일은 덮어쓰지 않는다.

폴더 전체를 Nano로 복사한 뒤 이 폴더에서 실행한다. 원본 학습 저장소, 인터넷, teacher, TensorRT 엔진은 필요하지 않다. 대상은 JetPack 4.x의 CUDA-enabled NVIDIA PyTorch(1.10 권장), Python 3.6+, NumPy, OpenCV 4 환경이다. JetPack과 Python ABI에 맞는 NVIDIA wheel을 사용한다. 일반 PyPI의 CPU 전용 torch로는 GPU 측정이 불가능하다.

```sh
python3 -c 'import torch, numpy, cv2; print(torch.__version__, torch.cuda.is_available())'
python3 run.py --model fd
for m in base r0 fd r2; do python3 run.py --model "$m" --image example.jpg --runs 100; done
```

`base`는 공식 Base, `r0`/`fd`/`r2`는 같은 D-Q 30k 부모의 원래 seed 20261207에서 10k 추가 학습한 배포 가중치다. 학습 전용 head는 포함하지 않는다. 체크포인트 출처와 SHA256은 [manifest.json](manifest.json)에 있다. 번들 모델 구현의 라이선스는 [LICENSE.ZipDepth](LICENSE.ZipDepth) 참조.

입력은 동일한 384×288 RGB, batch 1, FP32 eager다. 원본 비율이 4:3이 아니면 리사이즈로 변형된다. `outputs/`에 원본 **상대 역깊이** `.npy`(클수록 가까움), 영상별 min/max 시각화 `.png`, 성능 `.json`을 저장한다. PNG 밝기는 모델 간 절대거리 비교용이 아니다. 다른 영상 결과를 보존하려면 `--out`을 바꾼다.

5회 warmup 뒤 GPU 입력에서 GPU 출력까지 동기화한 요청 p50/p95이며 디코딩·전처리·저장은 제외한다. 메모리는 PyTorch allocator peak이지 보드 전체 RAM이 아니다. 보드 전체는 별도 터미널에서 `tegrastats`로 확인하고 전력 모드와 온도를 함께 기록한다. Nano 실측값이나 TensorRT/B3 속도가 아니다. 라벨 없는 실영상만으로 경계 순서나 전경 recall은 산출하지 않는다.
