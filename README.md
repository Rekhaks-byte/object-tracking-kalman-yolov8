# object-tracking-kalman-yolov8
Real-time vehicle detection and tracking on traffic video: YOLOv8n + ByteTrack, plus a constant-velocity Kalman filter written from scratch in NumPy (44% less trajectory jitter). ONNX benchmark (~1.4x faster on T4 GPU), ~62 FPS, and a Streamlit demo. Honest results: Kalman prediction did not beat hold-last-position on slow traffic.



https://github.com/user-attachments/assets/7e511aea-84df-45e8-ae06-faf7745f521a

