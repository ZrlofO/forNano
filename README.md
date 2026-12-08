# Jetson Nano: ZipDepth / D-Q

폴더 전체를 Nano로 복사한 뒤 이 폴더에서 실행한다. 원본 학습 저장소, 인터넷, teacher, TensorRT 엔진은 필요하지 않다. 대상은 JetPack 4.x의 CUDA-enabled NVIDIA PyTorch(1.10 권장), Python 3.6+, NumPy, OpenCV 4 환경이다. JetPack과 Python ABI에 맞는 NVIDIA wheel을 사용한다. 일반 PyPI의 CPU 전용 torch로는 GPU 측정이 불가능하다.

```sh
python3 -c 'import torch, numpy, cv2; print(torch.__version__, torch.cuda.is_available())'
python3 run.py --model fd
for m in base r0 fd r2; do python3 run.py --model "$m" --image example.jpg --runs 100; done
```

`base`는 공식 Base, `r0`/`fd`/`r2`는 같은 D-Q 30k 부모의 원래 seed 20261207에서 10k 추가 학습한 배포 가중치다. 학습 전용 head는 포함하지 않는다. 체크포인트 출처와 SHA256은 [manifest.json](manifest.json)에 있다. 번들 모델 구현의 라이선스는 [LICENSE.ZipDepth](LICENSE.ZipDepth) 참조.

입력은 동일한 384×288 RGB, batch 1, FP32 eager다. 원본 비율이 4:3이 아니면 리사이즈로 변형된다. `outputs/`에 원본 **상대 역깊이** `.npy`(클수록 가까움), 영상별 min/max 시각화 `.png`, 성능 `.json`을 저장한다. PNG 밝기는 모델 간 절대거리 비교용이 아니다. 다른 영상 결과를 보존하려면 `--out`을 바꾼다.

5회 warmup 뒤 GPU 입력에서 GPU 출력까지 동기화한 요청 p50/p95이며 디코딩·전처리·저장은 제외한다. 메모리는 PyTorch allocator peak이지 보드 전체 RAM이 아니다. 보드 전체는 별도 터미널에서 `tegrastats`로 확인하고 전력 모드와 온도를 함께 기록한다. Nano 실측값이나 TensorRT/B3 속도가 아니다. 라벨 없는 실영상만으로 경계 순서나 전경 recall은 산출하지 않는다.
