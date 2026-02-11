import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from keras.src.layers import BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D, GlobalAveragePooling2D
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from keras.models import save_model


#preparing all the datasets
gerador_treinamento = ImageDataGenerator(rescale= 1./255, vertical_flip = 7, horizontal_flip = False, zoom_range = 0.2)
dataset_treinamento = gerador_treinamento.flow_from_directory('C:\\Users\\HP\\PycharmProjects\\Classificador de Emocoes\\Directory\\FER-13\\train', target_size = (48, 48), batch_size = 8, class_mode = 'categorical', color_mode='grayscale',shuffle=True)

gerador_teste = ImageDataGenerator(rescale= 1./255)
dataset_teste = gerador_teste.flow_from_directory('C:\\Users\\HP\\PycharmProjects\\Classificador de Emocoes\\Directory\\FER-13\\test', target_size = (48, 48), batch_size = 1, class_mode = 'categorical', color_mode='grayscale',shuffle=False)

#creating cnn
network = Sequential()
network.add(Conv2D(filters= 32, kernel_size= (3, 3), padding='same', activation= 'relu', input_shape=(48, 48,1)))
network.add(BatchNormalization())
network.add(MaxPool2D(pool_size=(2, 2)))

network.add(Conv2D(filters= 64, kernel_size= (3, 3), padding='same', activation= 'relu'))
network.add(BatchNormalization())
network.add(MaxPool2D(pool_size=(2, 2)))

network.add(Conv2D(filters = 128, kernel_size= (3, 3), padding='same', activation= 'relu'))
network.add(BatchNormalization())
network.add(MaxPool2D(pool_size=(2, 2)))

network.add(GlobalAveragePooling2D())
network.add(Dense(units = 256, activation='relu'))
network.add(Dropout(0.5))
network.add(Dense(units = 128, activation='relu'))
network.add(Dropout(0.5))
network.add(Dense(units = 7, activation='softmax'))
network.summary()

network.compile(optimizer = 'adam', loss= 'categorical_crossentropy', metrics=['accuracy'])
controlador = network.fit(dataset_treinamento, epochs= 60)

plt.plot(controlador.history['accuracy'])
plt.plot(controlador.history['loss'])
plt.show()

previsoes = network.predict(dataset_teste)
previsoes = np.argmax(previsoes, axis = 1)

print(accuracy_score(dataset_teste.classes, previsoes))

cm = confusion_matrix(dataset_teste.classes, previsoes)
print(cm)

sns.heatmap(cm, annot=True)

print(classification_report(dataset_teste.classes, previsoes))


model_json = network.to_json() 

with open("network.json", "w") as json_file:
    json_file.write(model_json)

network_saved = save_model(network, 'C:\\Users\\HP\\PycharmProjects\\Classificador de Emocoes\\weights.hdf5')
