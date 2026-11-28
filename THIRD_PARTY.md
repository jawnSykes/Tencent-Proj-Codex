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
| Depth Pro 2 (apple-aiml-research/ml-depth-pro-2 @ aa389cb), timm 1.0.31 | Optional second calibration backend (`calibrate_background.py --depth-backend depthpro2`, `tools/compare_depth_backends.py`) for user-supplied backgrounds; under evaluation, not bundled. The project owner accepted the research-only, non-commercial model licence for this course/research use on 2026-11-28 | Code: Apple's own permissive licence (keep its notice): https://github.com/apple-aiml-research/ml-depth-pro-2. **Weights: Apple Machine Learning Research Model License, research and non-commercial use only**; derivatives stay research-only, and any redistribution must include the agreement and Apple's attribution notice. Downloaded at run time from `ml-site.cdn-apple.com` into a local or cluster cache (`$HF_HOME/depthpro2`), never into the repository, `web/assets/` or the handoff (the handoff refuses `*.pt` and other weight files). timm Apache-2.0 |
| SAM 2 (facebookresearch/sam2 @ 2b90b9f), SAM 2.1 checkpoints | Optional `tools/segment_sam2.py` foreground masks for `prepare.py --method mask`; not bundled | Code and checkpoints Apache-2.0: https://github.com/facebookresearch/sam2; weights (`facebook/sam2.1-hiera-*`) download from Hugging Face at run time; its cc_torch component carries its own license file (LICENSE_cctorch) |
| imageio-ffmpeg 0.6.0 | Optional example-asset encoder | BSD-2-Clause wrapper; bundled FFmpeg binary has its own build/license notices: https://github.com/imageio/imageio-ffmpeg |

The generated garden, animated toy, its diagnostic depth, and single-track WebM writer are implemented in this repository. The garden pair is a synthetic diagnostic asset. Its random seed is fixed in the scene metadata, and its depth comes from known synthetic geometry.

The four real-footage pairs use original-resolution **dog, camel, elephant and breakdance-flare** sequences and their manual annotations from DAVIS. The retired tennis media has been removed. The archive README states that sequences not otherwise listed are owned by the DAVIS authors; these selected sequences do not appear in its third-party source list. Follow the archive's **Terms of Use: CC BY-NC 4.0**, including attribution, noncommercial use and notice of adaptations. Original documentation is preserved at `web/assets/examples/DAVIS-README.md` and `DAVIS-SOURCES.md`; the app provides `web/assets/examples/credits.html`.

Credit: Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alexander Sorkine-Hornung, Luc Van Gool, and the DAVIS project. References: *A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation*, CVPR 2016; *The 2017 DAVIS Challenge on Video Object Segmentation*, arXiv:1704.00675, 2017.

Adaptations: frame-sequence encoding at 24 FPS, background-feature registration and fixed crops, foreground translation normalization, boundary filtering of supplied masks, calibrated placement, appearance adjustment, and approximate annotation-based actor-depth layers. The articulated foreground animation is original recorded motion. It is not a generated 3D animation or learned re-animation. Real-case depth is approximate; it is not RGB-estimated geometry or a relighting-bonus claim. No course footage or model-generated art is included.

No pretrained model or model weights are bundled. The supplied-mask import path accepts externally generated masks. The optional `tools/segment_sam2.py` downloads SAM 2.1 weights at run time into a local or cluster cache (docs/CLUSTER.md), never into `web/assets/` or the handoff payload. The same holds for the MoGe-2 and Depth Pro 2 weights used by the optional calibration tools. Scenes calibrated with Depth Pro 2 are local, git-ignored outputs for research use under its model licence. The bundled example masks remain the DAVIS manual annotations.

The simple in-app compositing baseline uses the public chroma/GrabCut/mask workflow with conventional alpha blending. It has not been independently approved as the course baseline. DiffusionRenderer, UniRelight, and FrameDiffuser remain background references from the spec; none is reproduced or bundled.
