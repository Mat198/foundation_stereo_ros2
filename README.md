# Foundation Stereo ROS 2 Inference Node

Este nó ROS 2 executa inferência do modelo Foundation Stereo em tempo real, recebendo imagens estéreo calibradas e produzindo:
- **Mapa de disparidade** (imagem)
- **Mapa de profundidade** (imagem)
- **Nuvem de pontos 3D** (PointCloud2)

## Características

- ✅ **Comunicação intraprocesso (IPC)** para melhor performance
- ✅ **Sincronização de mensagens** com `message_filters`
- ✅ **Suporte a GPU/CPU**
- ✅ **Modo low_memory** para dispositivos com recursos limitados
- ✅ **Calibração dinâmica** de câmera a partir de `CameraInfo`
- ✅ **Modo misto de precisão** (mixed precision) para inferência rápida

## Instalação

### Pré-requisitos

1. ROS 2 (testado em Humble)
2. Python 3.8+
3. PyTorch com suporte CUDA
4. cv_bridge
5. image_transport
6. message_filters

### Build

```bash
cd ros2_inference/foundation_stereo_node
colcon build --packages-select foundation_stereo_node
source install/setup.bash
```

## Uso

### Nó Mínimo

```bash
# Com modelo checkpoint
ros2 run foundation_stereo_node foundation_stereo_inference_node.py \
  --ros-args -p model_path:=/path/to/checkpoint.pth
```

### Launch File

```bash
# Com configurações padrão
ros2 launch foundation_stereo_node foundation_stereo.launch.py

# Com modelo personalizado
ros2 launch foundation_stereo_node foundation_stereo.launch.py \
  model_path:=/path/to/checkpoint.pth device:=cuda max_disp:=192
```

## Tópicos

### Subscrições

- `camera/left/image_rect` (sensor_msgs/Image): Imagem esquerda retificada (RGB)
- `camera/left/camera_info` (sensor_msgs/CameraInfo): Informações de calibração câmera esquerda
- `camera/right/image_rect` (sensor_msgs/Image): Imagem direita retificada (RGB)
- `camera/right/camera_info` (sensor_msgs/CameraInfo): Informações de calibração câmera direita

### Publicações

- `disparity` (sensor_msgs/Image): Mapa de disparidade (float32)
- `depth` (sensor_msgs/Image): Mapa de profundidade (float32, em metros)
- `point_cloud` (sensor_msgs/PointCloud2): Nuvem de pontos 3D colorida

## Parâmetros

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `model_path` | string | "" | Caminho para checkpoint do modelo |
| `device` | string | "cuda" | Dispositivo (cuda/cpu) |
| `max_disp` | int | 192 | Disparidade máxima (pixels) |
| `iters` | int | 12 | Número de iterações GRU |
| `low_memory` | bool | false | Modo low-memory habilitado |
| `vit_size` | string | "vitl" | Tamanho ViT (vits/vitb/vitl) |
| `n_downsample` | int | 2 | Estágios de downsample |
| `n_gru_layers` | int | 3 | Camadas GRU |
| `corr_radius` | int | 4 | Raio de correlação |
| `corr_levels` | int | 3 | Níveis de correlação |
| `mixed_precision` | bool | true | Modo misto de precisão |

## Comunicação Intraprocesso (IPC)

O nó é configurado para usar **comunicação intraprocesso**, que oferece:

1. **Performance**: Zero-copy entre processos no mesmo nó
2. **Latência baixa**: Sem serialização/desserialização de mensagens
3. **Facilidade de integração**: Nó pode ser incluído em aplicações C++/Python

### Habilitando IPC

A IPC é automaticamente habilitada quando o nó executa em um único executor. Para máxima performance:

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch foundation_stereo_node foundation_stereo.launch.py
```

## Exemplo de Integração

### Python Subscriber

```python
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from cv_bridge import CvBridge

class DisparityConsumer(Node):
    def __init__(self):
        super().__init__('disparity_consumer')
        self.bridge = CvBridge()
        
        # Subscribe com IPC
        self.create_subscription(
            Image, 
            'foundation_stereo/disparity',
            self.disp_callback,
            10
        )
    
    def disp_callback(self, msg):
        disp_array = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        # Processar disparidade
        pass
```

## Estrutura do Projeto

```
foundation_stereo_node/
├── CMakeLists.txt
├── package.xml
├── README.md
├── foundation_stereo_node/
│   ├── __init__.py
│   └── foundation_stereo_inference_node.py
└── launch/
    ├── foundation_stereo.launch.py
    └── foundation_stereo_with_camera.launch.py
```

## Troubleshooting

### CUDA out of memory
Use o parâmetro `low_memory:=true`:
```bash
ros2 launch foundation_stereo_node foundation_stereo.launch.py low_memory:=true
```

### Nuvem de pontos vazia
Verifique se `camera_info` está sendo publicada com matriz de câmera válida.

### Inferência lenta
Aumente o `max_disp` apenas se necessário e ajuste `iters` (mais iterações = mais acurado mas mais lento).

## Referências

- [Foundation Stereo Paper](https://github.com/autonomousvision/foundation-stereo)
- [ROS 2 Documentation](https://docs.ros.org/en/humble/)
- [Intraprocess Communication](https://docs.ros.org/en/humble/Concepts/About-Domain-IDs.html)
