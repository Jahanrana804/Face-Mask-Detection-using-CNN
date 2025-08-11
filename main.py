
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
import streamlit as st
from tensorflow.keras.callbacks import EarlyStopping # type: ignore

with_mask_file= os.listdir('C:\\Users\\Jahanzaeb\\Desktop\\internship\\Mask detection\\data\\with_mask')
without_mask_file= os.listdir('C:\\Users\\Jahanzaeb\\Desktop\\internship\\Mask detection\\data\\without_mask')


# print("the number of images with mask: ",len(with_mask_file))
# print("the number of images without mask: ",len(without_mask_file))

#creating labels
with_mask_labels=[1]*3725
without_mask_labels=[0]*3828

labels=with_mask_labels+without_mask_labels
# print(len(labels))

# IMAGE PROCESSING

#convert images into numpy arrays
# Set folder paths as strings
with_mask_path = 'C:\\Users\\Jahanzaeb\\Desktop\\internship\\Mask detection\\data\\with_mask\\'
without_mask_path = 'C:\\Users\\Jahanzaeb\\Desktop\\internship\\Mask detection\\data\\without_mask\\'

# Get list of files in folders
with_mask_file = os.listdir(with_mask_path)
without_mask_file = os.listdir(without_mask_path)

data = []

for img_file in with_mask_file:
    image = Image.open(with_mask_path + img_file)
    image = image.resize((128,128))
    image = image.convert('RGB')
    image = np.array(image)
    data.append(image)

for img_file in without_mask_file:
    image = Image.open(without_mask_path + img_file)
    image = image.resize((128,128))
    image = image.convert('RGB')
    image = np.array(image)
    data.append(image)


#converting image list and label list into numpy array
x=np.array(data)
y=np.array(labels)


#traint test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)

#scaling the data
x_train_scaled=x_train/255
x_test_scaled=x_test/255

x_train_scaled[0]

# Building CNN



num_of_classes=2
model=keras.Sequential()
#convelutional layer
model.add(keras.layers.Conv2D(32,kernel_size=(3,3),activation='relu',input_shape=(128,128,3)))
#pooling layer
model.add(keras.layers.MaxPooling2D(pool_size=(2,2)))
#flattening layer
model.add(keras.layers.Flatten())
#dense layer
model.add(keras.layers.Dense(256,activation='relu'))
model.add(keras.layers.Dropout(0.5))

model.add(keras.layers.Dense(64,activation='relu'))
model.add(keras.layers.Dropout(0.5))

#output layer
model.add(keras.layers.Dense(num_of_classes,activation='sigmoid'))

#compile the neural network
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['acc'])

#train nueral network
model.fit(x_train_scaled,y_train,validation_split=0.1,epochs=5)
# Save the model
model.save("mask_model.h5")


loss,accuracy=model.evaluate(x_test_scaled,y_test)
print("test accuracy: ", accuracy)


from sklearn.metrics import classification_report
y_pred = model.predict(x_test_scaled)
y_pred_classes = np.argmax(y_pred, axis=1)

print(classification_report(y_test, y_pred_classes))
