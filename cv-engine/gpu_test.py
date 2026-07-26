import torch
print(f"현재 버전: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")

# 2. 현재 사용 중인 장치 번호 (결과: 0)
print(f"현재 디바이스 번호: {torch.cuda.current_device()}")

# 3. 장치 이름 확인 (결과: NVIDIA GeForce RTX 3050)
print(f"디바이스 이름: {torch.cuda.get_device_name(0)}")