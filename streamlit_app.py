import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
from model import Net
import io

st.set_page_config(page_title='CIFAR-10 Classifier', layout='centered')
st.title('CIFAR-10 Image Classifier')

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

@st.cache_resource
def load_model(path='./cifar_net.pth'):
    model = Net()
    model.load_state_dict(torch.load(path, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

uploaded_file = st.file_uploader('Загрузите изображение (jpg/png)', type=['jpg','jpeg','png'])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Загруженное изображение', use_column_width=True)

    # Подготовка и предсказание
    input_tensor = transform(image).unsqueeze(0)  # shape: [1,3,32,32]
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        prob, pred = torch.max(probs, 1)
        pred_class = classes[pred.item()]
        st.markdown(f'**Предсказанный класс:** {pred_class} **Вероятность:** {prob.item():.3f}')

    # Показываем top-3
    topk = torch.topk(probs, k=3)
    st.write('Top-3:')
    for i in range(3):
        idx = topk.indices[0,i].item()
        p = topk.values[0,i].item()
        st.write(f'{i+1}. {classes[idx]} — {p:.3f}')