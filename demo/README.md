# Streamlit 영상 데모

모델은 상위 폴더의 다섯 가중치를 그대로 사용한다. 기본값은 SpatialDist + KD 3.441M 및 `nano` FP32 실행 경로다.
비교가 필요하면 같은 체크포인트로 `table6`를 선택한다.
원본 Jetson Nano 또는 Orin Nano에서 CUDA PyTorch, NumPy, OpenCV가 먼저 작동해야 한다.
보드 또는 CUDA를 확인할 수 없으면 데모는 중단하며 외부 서버에서 대신 추론하지 않는다.

Jetson의 `forNano` 루트에서:

```sh
sudo apt install ffmpeg
# 원본 Nano에서 Python 3.6 사용 시에만: python3 -m pip install --user 'pip==21.3.1'
python3 -m pip install --user -r demo/requirements.txt
python3 -m streamlit run demo/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --server.maxUploadSize 50 --browser.gatherUsageStats false
```

신뢰할 수 있는 LAN에서 `http://<Jetson-IP>:8501`을 연다. 별도 인증이 없으므로 인터넷에 직접 공개하지 않는다.
MP4/MOV/MKV를 업로드하고 모델을 선택하면 Jetson이 원본과 상대 역깊이를 좌우로 붙인 무음 H.264 영상을 생성한다
(FFmpeg `libx264` 필요). 보라색은 멀고 노란색은 가깝다. 임시 입력·출력은 작업 후 삭제된다.

터미널에서도 직접 영상 링크나 로컬 파일을 처리할 수 있다. 기존 출력 파일과 다른 경로를 지정한다.

```sh
python3 video.py /path/to/input.mp4 --model spatialdist_3.4M --device cuda --runtime nano -o depth.mp4
```

영상용 지표는 384×288, 배치 1, 첫 프레임 워밍업 5회 후 실제 영상 프레임들의 평균 forward 시간 기준이다.
디코딩·렌더링·인코딩은 제외한다. **제출용 384×384 / 20+200 / 중앙값 FPS와 다르다.**
제출용 실행과 로그는 [루트 README](../README.md)를 따른다.
