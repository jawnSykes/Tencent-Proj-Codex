# Components and data provenance

Original project code is intentionally unlicensed; see [LICENSING.md](LICENSING.md). The terms below describe third-party components and media, not a blanket code license.

| Component | Use | License/source |
| --- | --- | --- |
| Browser WebGL2, native video decoding, WebCodecs/MediaRecorder | Rendering, playback, demo encoding | Browser APIs; browser distribution licenses apply |
| OpenCV Python 4.12.0.88 | Optional offline segmentation, flow, video I/O | Apache-2.0 for OpenCV; bundled wheel dependencies have their own notices: https://github.com/opencv/opencv-python |
| NumPy 2.2.6 | Optional preparation arrays | BSD-3-Clause: https://numpy.org |
| Playwright 1.64.1 | Development browser testing | Apache-2.0: https://github.com/microsoft/playwright |
| Chromium downloaded by Playwright | Development browser testing | Chromium BSD-style license and third-party notices |
| DAVIS 2017/2016 dataset | Real RGB sequences and supplied manual object masks | Dataset Terms of Use: CC BY-NC 4.0; https://davischallenge.org/ |
| MoGe-2 (microsoft/MoGe @ 0744441), PyTorch 2.15 | Optional `tools/calibrate_background.py` monocular geometry for user-supplied backgrounds; not bundled | MoGe code MIT: https://github.com/microsoft/MoGe; weights (`Ruicheng/moge-2-*`) download from Hugging Face at run time under their model-card terms; PyTorch BSD-3-Clause |
| imageio-ffmpeg 0.6.0 | Optional example-asset encoder | BSD-2-Clause wrapper; bundled FFmpeg binary has its own build/license notices: https://github.com/imageio/imageio-ffmpeg |

The generated garden, animated toy, its diagnostic depth, and single-track WebM writer are implemented in this repository. The garden pair is a synthetic diagnostic asset. Its random seed is fixed in the scene metadata, and its depth comes from known synthetic geometry.

The four real-footage pairs use original-resolution **dog, camel, elephant and breakdance-flare** sequences and their manual annotations from DAVIS. The retired tennis media has been removed. The archive README states that sequences not otherwise listed are owned by the DAVIS authors; these selected sequences do not appear in its third-party source list. Follow the archive's **Terms of Use: CC BY-NC 4.0**, including attribution, noncommercial use and notice of adaptations. Original documentation is preserved at `web/assets/examples/DAVIS-README.md` and `DAVIS-SOURCES.md`; the app provides `web/assets/examples/credits.html`.

Credit: Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alexander Sorkine-Hornung, Luc Van Gool, and the DAVIS project. References: *A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation*, CVPR 2016; *The 2017 DAVIS Challenge on Video Object Segmentation*, arXiv:1704.00675, 2017.

Adaptations: frame-sequence encoding at 24 FPS, background-feature registration and fixed crops, foreground translation normalization, boundary filtering of supplied masks, calibrated placement, appearance adjustment, and approximate annotation-based actor-depth layers. The articulated foreground animation is original recorded motion. It is not a generated 3D animation or learned re-animation. Real-case depth is approximate; it is not RGB-estimated geometry or a relighting-bonus claim. No course footage or model-generated art is included.

No pretrained model or model weights are bundled. The supplied-mask import path can accept externally generated masks, but the user must obtain the relevant model/data licenses separately. SAM 2 is an optional external preparation choice mentioned in the workflow, not an installed dependency or an implemented learned segmentation backend.

The simple in-app compositing baseline uses the public chroma/GrabCut/mask workflow with conventional alpha blending. It has not been independently approved as the course baseline. DiffusionRenderer, UniRelight, and FrameDiffuser remain background references from the spec; none is reproduced or bundled.
