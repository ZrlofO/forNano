"""Local Streamlit interface for the Jetson Nano."""
import fcntl
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import DEFAULT, HERE, MODELS, board_name, is_nano
from video import VIDEO_MODELS, convert


def main():
    st.title('SuperDepth · Jetson Nano')
    if not is_nano(board_name()) or not torch.cuda.is_available():
        st.error('Jetson Nano 또는 Orin Nano와 CUDA 지원 PyTorch가 필요합니다. 다른 장치에서는 추론하지 않습니다.')
        return
    labels = {n: '{} ({:.3f}M)'.format('ZipDepth Base' if n == 'base' else 'SpatialDist + KD',
                                       MODELS[n]['params']/1e6) for n in VIDEO_MODELS}
    model_name = st.selectbox('모델', VIDEO_MODELS, index=VIDEO_MODELS.index(DEFAULT), format_func=labels.__getitem__)
    runtime = st.selectbox('FP32 실행 경로', ('nano', 'table6'))
    upload = st.file_uploader('영상 업로드 (MP4, MOV, MKV)', type=['mp4', 'mov', 'mkv'])
    if upload is None or not st.button('Depth 예측'):
        return

    with (HERE/'manifest.json').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            st.warning('다른 영상이 Nano에서 처리 중입니다. 완료된 뒤 다시 실행하세요.')
            return
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/('input' + Path(upload.name).suffix.lower())
            output = Path(tmp)/'comparison.mp4'
            upload.seek(0)
            with source.open('wb') as f:
                shutil.copyfileobj(upload, f)
            try:
                with st.spinner('Nano에서 depth 예측 중…'):
                    stats = convert(str(source), output, 'cuda', compare=True, model_name=model_name, runtime=runtime)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                st.error('처리 실패: {}'.format(error))
                return
            a, b, c = st.columns(3)
            a.metric('영상 평균 추론 FPS', '{:.2f}'.format(stats['fps']))
            b.metric('평균 latency', '{:.2f} ms'.format(stats['mean_ms']))
            c.metric('P95 latency', '{:.2f} ms'.format(stats['p95_ms']))
            st.caption('{} · {} · {}프레임 · 배치 1 · GPU forward만 측정 (warm-up 5회 제외)'.format(
                labels[model_name], runtime, stats['frames']))
            st.write('왼쪽: 원본 RGB · 오른쪽: 상대 역깊이 (보라색은 멀고 노란색은 가까움). 재생 바로 함께 탐색하세요.')
            st.video(str(output))


if __name__ == '__main__':
    main()
