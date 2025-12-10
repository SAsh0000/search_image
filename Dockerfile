FROM pytorch/pytorch:2.7.0-cuda11.8-cudnn9-runtime

RUN python3 -m pip install --no-cache-dir \
    open_clip_torch \
    jupyterlab==4.2.1 \
    ipywidgets==8.1.3 \
    matplotlib \
    tqdm \
    ipykernel==6.29.4 \
    datasets \ 
    scikit-learn \
    japanize-matplotlib
