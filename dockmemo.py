import numpy as np
import time

data = []
try:
    for i in range(1, 100):
        # 每次申请 1GB 内存
        data.append(np.ones((1024, 1024, 1024 // 8), dtype=np.uint8))
        print(f"目前已占用约 {i} GB 内存")
        time.sleep(0.1)
except Exception as e:
    print(e)