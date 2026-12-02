
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score 

datadir = "."

folders = ["train", "val", "test"]
categories = ["fractured", "not fractured"]

for folder in folders: #بحسب عدد الصور 
    print("\n", folder)

    for category in categories:
        path = os.path.join(datadir, folder, category) #بوصل للفولدر اللى فى الصور

        images = os.listdir(path) 

        print(category, ":", len(images))

#storing الصور بعد الresize
training_data = []
testing_data = []
validation_data = []

img_size = 60

# training data
for category in categories:
    path = os.path.join(datadir, "train", category)
    class_num = categories.index(category) #تحويل اسم الصوره الى رقم ك class label 

    for img in os.listdir(path):
        try:   #بيتعامل مع اليرور من غير مايوقف 
            img_array = cv2.imread(os.path.join(path, img))
            if img_array is None:
                continue

            new_array = cv2.resize(img_array, (img_size, img_size)) # بوحد ابعاد الصوره قبل ال cnn
            training_data.append([new_array, class_num]) # بحفظ الصوره وال label بتعها مع بعض

        except Exception as e:
            print(e)

# testing data
for category in categories:
    path = os.path.join(datadir, "test", category)
    class_num = categories.index(category)

    for img in os.listdir(path):
        try:
            img_array = cv2.imread(os.path.join(path, img))
            if img_array is None:
                continue

            new_array = cv2.resize(img_array, (img_size, img_size))
            testing_data.append([new_array, class_num])

        except Exception as e:
            print(e)

# validation data
for category in categories:
    path = os.path.join(datadir, "val", category)
    class_num = categories.index(category)

    for img in os.listdir(path):
        try:
            img_array = cv2.imread(os.path.join(path, img))
            if img_array is None:
                continue

            new_array = cv2.resize(img_array, (img_size, img_size))
            validation_data.append([new_array, class_num])

        except Exception as e:
            print(e)

print("training images:", len(training_data))
print("testing images:", len(testing_data))
print("validation images:", len(validation_data))

len(training_data)

# training data
X_train = np.array([i[0] for i in training_data]) # بحول الداتا ل numpy array 
                                                  #عشان الصور عباره عن matrix من الارقام ال pixels
                                                  # باستخرج الصور اللى label بتاعها 0 فى ال  x-train 

y_train = np.array([i[1] for i in training_data])# بحول الداتا ل numpy array 
                                                 # باستخرج الصور اللى label بتاعها 1 فى ال  y-train

# testing data
X_test = np.array([i[0] for i in testing_data])
y_test = np.array([i[1] for i in testing_data])

# validation data
X_val = np.array([i[0] for i in validation_data])
y_val = np.array([i[1] for i in validation_data])

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

print("Train classes:", np.unique(y_train, return_counts=True))
print("Validation classes:", np.unique(y_val, return_counts=True))
print("Test classes:", np.unique(y_test, return_counts=True))

X_train = X_train / 255.0    #بحول البيكسل الى نطاق من 0الى 1
X_test = X_test / 255.0
X_val = X_val / 255.0

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)

print("\nTraining labels:")
print(np.unique(y_train, return_counts=True))

print("\nValidation labels:")
print(np.unique(y_val, return_counts=True))

print("\nTesting labels:")
print(np.unique(y_test, return_counts=True))


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPool2D, Flatten

model = Sequential()

model.add(Conv2D(filters=32, kernel_size=5, strides=(1, 1), padding='same', activation='relu', input_shape=(img_size, img_size, 3)))
#filters=32عدد الفلتر بيطلع معلومات وخصائص الصوره 
#kernel_size=5 حجم الفلتر 5*5    
#strides=(1, 1) عدد الخطوات اللى بيتحرك بيها الفلتر على الصوره  
#padding='same'  لو الصوره صغيره بيضيف بيكسلات عشان يقدر يطبق الفلتر على كل الصوره  
# activation  تضيف للموديل القدرة على انه يتعلم العلاقات غير الخطي
# 'relu'  تحول أي قيمة سالبة إلى صفر، وتسيب القيم الموجبة زاى ما هي
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2), padding="valid"))
#Maxpooling بتقلل ابعاد ال feature maps  وتحتفظ اكبر قيمه فى كل مريع من الصوره
#pool_size=(2, 2) حجم المربع اللى بيختاره عشان يختار اكبر قيمه فيه
#strides=(2,2) عدد الخطوات اللى بيتحرك بيها المربع  على الصوره
model.add(Conv2D(filters=64, kernel_size=5, strides=(1, 1), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2), padding="valid"))
model.add(Conv2D(filters=128, kernel_size=5, strides=(1, 1), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2), padding="valid"))
#علشان الموديل يفهم تفاصيل الصورة بشكل تدريجي وياخد معلومات الطبقه اللى قبلها ويفهم تفاصيل اكتر 
#يبنزود الفلتر عشان بندي الطبقات الأعمق فلاتر أكتر علشان تقدر تتعلم أنواع أكتر من الخصائص
#الـ MaxPooling بعد كل Conv2D فبيقلل الأبعاد علشان حجم البيانات ما يفضلش كبير
model.add(Flatten())
#البيانات بتكون عبارة عن مجموعة Feature Maps، يعني مصفوفات متعددة 
#لكن طبقات Dense محتاجة تستقبل البيانات في صورة vector واحد
#Flatten بيحول الـ Feature Maps دي صف واحد عشان يقدر يدخلها في طبقة Dense
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
#الـ Dense هي طبقة بتاخد الخصائص اللي الموديل طلعها  من الصورة، ويبدأ يتعلم إزاي يستخدم الخصائص دي علشان تحدد الصورة فيها كسر ولا لأ
#كل Neuron من الـ 64 بتستقبل المعلومات اللي جاية من طبقة Flatten، وتعمل عليها حسابات، وتطلع ناتج
#بعد الحسابات، الناتج بيعدي على دالة التنشيط Activation Function
model.add(Dense(2, activation='softmax'))
#أول neuron مسؤول عن fractured
#تانى  neuron مسؤول عن not fractured 
#والـ softmax بتحول النواتج لاحتمالات، والموديل بيختار الفئة ليها الاحتمال الأكبر.
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# loss بتحسب الفرق بين توقعات الموديل والنتائج الحقيقية.
# استخدمنا sparse_categorical_crossentropy لأن الـ labels عندنا أرقام (0 و 1)

# optimizer مسؤول عن تعديل الـ weights ,لتقليل loss
# adam algorithm اللى بيتحسن ال weights 
# training the model

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_val, y_val)
)


# evaluate training data
train_loss, train_accuracy = model.evaluate(X_train, y_train)

# evaluate validation data
val_loss, val_accuracy = model.evaluate(X_val, y_val)

# evaluate testing data
test_loss, test_accuracy = model.evaluate(X_test, y_test)


# save the trained model
model.save("fracture_cnn_model.keras")
 

print("Train Accuracy:", train_accuracy)
print("Validation Accuracy:", val_accuracy)
print("Test Accuracy:", test_accuracy)

print("Train Loss:", train_loss)
print("Validation Loss:", val_loss)
print("Test Loss:", test_loss)

# predictions
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)


# confusion matrix

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=categories
    )
)
print("Precision per class:", precision_score(y_test, y_pred, average=None))
print("Recall per class:", recall_score(y_test, y_pred, average=None))
print("F1-score per class:", f1_score(y_test, y_pred, average=None))