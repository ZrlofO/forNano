"""Local Streamlit interface for the Jetson Nano."""
import fcntl
import shutil
import subprocess
import tempfile
from pathlib import Path

import streamlit as st
import torch

from run import HERE
from video import VIDEO_MODELS, convert


def main():
    st.title('SuperDepth · Jetson Nano')
    board = Path('/proc/device-tree/model')
    if (not board.is_file() or b'jetson nano' not in board.read_bytes().lower()
            or not torch.cuda.is_available()):
        st.error('Jetson Nano 보드와 CUDA 지원 PyTorch가 필요합니다. 다른 장치에서는 추론하지 않습니다.')
        return
    labels = {'superdepth': 'SuperDepth (96/160)', 'base': 'ZipDepth Base (원본)',
              'superdepth_npu': 'SuperDepth (96/160, NPU형)',
              'base_npu': 'ZipDepth Base (공식 NPU형)',
              'superdepth_120_216': 'SuperDepth (120/216, GPU형)',
              'superdepth_120_216_npu': 'SuperDepth (120/216, NPU형)'}
    model_name = st.selectbox('모델', VIDEO_MODELS, format_func=labels.__getitem__)
    if model_name.endswith('_npu'):
        st.caption('NPU 호환 업샘플러입니다. Jetson Nano에서는 CUDA GPU로 실행합니다.')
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
                    stats = convert(str(source), output, 'cuda', compare=True, model_name=model_name)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                st.error('처리 실패: {}'.format(error))
                return
            a, b, c = st.columns(3)
            a.metric('순수 추론 FPS', '{:.2f}'.format(stats['fps']))
            b.metric('평균 latency', '{:.2f} ms'.format(stats['mean_ms']))
            c.metric('P95 latency', '{:.2f} ms'.format(stats['p95_ms']))
            st.caption('{} · {}프레임 · 배치 1 · GPU forward만 측정 (warm-up 5회 제외)'.format(
                labels[model_name], stats['frames']))
            st.write('왼쪽: 원본 RGB · 오른쪽: 상대 역깊이 (보라색은 멀고 노란색은 가까움). 재생 바로 함께 탐색하세요.')
            st.video(str(output))


if __name__ == '__main__':
    main()
