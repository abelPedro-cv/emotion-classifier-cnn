import cv2
import numpy as np
import tensorflow as tf
from PIL.ImageOps import grayscale
from tensorflow.keras.models import load_model

video_capture = cv2.VideoCapture(0)
cascade_classifierr = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')


with open('network.json', 'r') as json_file:
    json_network_data = json_file.read()

network_loaded = tf.keras.models.model_from_json(json_network_data)
network_loaded.load_weights('C:\\Users\\HP\\PycharmProjects\\Classificador de Emocoes\\weights.hdf5')

emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

while True:
    ret, frame = video_capture.read()

    if ret:
        grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cascade_classifierr.detectMultiScale(grayscale_frame)

        for x, y, w, h in face:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            roi_gray = grayscale_frame[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi_gray = roi_gray/255.0
            roi_gray = np.expand_dims(roi_gray, axis = -1)
            roi_gray = np.expand_dims(roi_gray, axis = 0)
            print(roi_gray.shape)

            previsoes = network_loaded.predict(roi_gray)
            print(previsoes)
            real_emotion = emotions[np.argmax(previsoes)]
            cv2.putText(frame, real_emotion, (x, y-20), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        cv2.imshow('Video', frame)
        #cv2.imshow('Face', roi_gray)



video_capture.release()
cv2.destroyAllWindows()