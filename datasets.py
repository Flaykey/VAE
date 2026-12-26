import pickle
import numpy as np
def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict


train_path = "dataset/cifar-10-batches-py/data_batch_"
test_path = "dataset/cifar-10-batches-py/test_batch"

classes = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

def getTrainData():
    data = []
    labels = []
    for i in range(1,6):
        temp = unpickle(train_path + str(i))
        data.append(temp[b'data'].reshape(10000,3,32,32))
        labels.append(temp[b'labels'])
    
    data = np.concatenate(data,axis=0) / 255
    labels = np.concatenate(labels,axis=0)

    return data , labels

def getTestData():
    data = []
    labels = []
    temp = unpickle(test_path)
    data = temp[b'data'].reshape(10000,3,32,32) / 255
    labels= temp[b'labels']

    print(data.shape)

    return data , labels
