import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

cnn_sizes = np.array([2, 4, 6, 8])
image_sizes = np.array([28, 64, 128, 256])
acceptance_rate = np.random.rand(len(cnn_sizes), len(image_sizes))  # fake rates

X, Y = np.meshgrid(cnn_sizes, image_sizes)
Z = acceptance_rate.T  # shape must match mesh

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap='viridis')

ax.set_xlabel("CNN Layers")
ax.set_ylabel("Image Size")
ax.set_zlabel("Acceptance Rate")
fig.colorbar(surf, shrink=0.5, aspect=10)
plt.title("Acceptance Rate Surface")
plt.show()

####################################################################################################

# import plotly.express as px
# import pandas as pd
# import numpy as np

# # Example data
# np.random.seed(0)
# cnn_sizes = [2, 4, 6, 8]
# image_sizes = [28, 64, 128, 256]
# data = []

# for cnn in cnn_sizes:
#     for img in image_sizes:
#         for _ in range(5):  # simulate 5 runs per combo
#             accepted = np.random.choice([0, 1], p=[0.3, 0.7])
#             data.append({"cnn": cnn, "image": img, "accepted": accepted})

# df = pd.DataFrame(data)

# # Plot
# fig = px.scatter_3d(
#     df, x="cnn", y="image", z="accepted",
#     color="accepted", symbol="accepted",
#     labels={"cnn": "CNN Layers", "image": "Image Size", "accepted": "Accepted"},
#     title="3D Acceptance Plot of Scheduling Algorithm"
# )

# fig.update_traces(marker=dict(size=5))
# fig.show()

####################################################################################################

# import matplotlib.pyplot as plt
# import numpy as np

# cnn_sizes = [2, 4, 6, 8]
# image_sizes = [28, 64, 128, 256]
# acceptance_rate = np.random.rand(len(cnn_sizes), len(image_sizes))  # dummy values

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')

# _x = np.arange(len(cnn_sizes))
# _y = np.arange(len(image_sizes))
# _xx, _yy = np.meshgrid(_x, _y)
# x, y = _xx.ravel(), _yy.ravel()
# z = np.zeros_like(x)
# dx = dy = 0.5
# dz = acceptance_rate.T.ravel()

# ax.bar3d(x, y, z, dx, dy, dz, shade=True, color='skyblue')

# ax.set_xticks(_x + dx / 2)
# ax.set_xticklabels(cnn_sizes)
# ax.set_yticks(_y + dy / 2)
# ax.set_yticklabels(image_sizes)
# ax.set_xlabel('CNN Layers')
# ax.set_ylabel('Image Size')
# ax.set_zlabel('Acceptance Rate')
# plt.title("3D Bar Chart: Scheduling Acceptance Rate")
# plt.show()
