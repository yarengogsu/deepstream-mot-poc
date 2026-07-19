# deepstream-mot-poc

Goal

Evaluate whether NVIDIA's official DeepStream tracking stack provides
better ID stability than YOLO11s + ByteTrack on occlusion-heavy videos.

This repository is an isolated Proof of Concept.

Current pipeline:
YOLO11s + ByteTrack

Experimental pipeline:
NVIDIA DeepStream + official NVIDIA detector + official NVIDIA tracker

The better-performing solution may later be integrated into the SAFİR project.
