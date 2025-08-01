import streamlit as st 
import ultralytics 
from PIL import Image
import tempfile

st.set_page_config(page_title='Object Detection',page_icon='🔎',layout='wide')
st.title('Object Detection using :blue[yolo] model ')

st.subheader(f'''
             This page detects the object present in the given image using YOLO model trained on the COCO dataset
             ''')
input_image = st.file_uploader('Upload the image here',type=['png','jpg','jpeg'])

if input_image:
    img = Image.open(input_image)
    st.image(img,caption='Uploaded Image',use_column_width=True)
    with tempfile.NamedTemporaryFile(suffix='.jpg',delete=False) as temp:
        img.save(temp)
        temp_path = temp.name
        
    model = ultralytics.YOLO('yolov5s.pt')
    result = model(temp_path)
    result_image = result[0].plot()
    st.image(result_image,caption='Detected Image',use_column_width=True)
    st.json(result[0].to_json())