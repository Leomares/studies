import os
import shutil
import kagglehub

class MNIST:
    
    def __init__(self):
        self.path = None
        self.files = [
            't10k-images.idx3-ubyte',
            't10k-labels.idx1-ubyte',
            'train-images.idx3-ubyte',
            'train-labels.idx1-ubyte',
        ]
        self.train_data = {}
        self.test_data = {}

    def fetch_dataset(self, destination = None):
        if self.path is not None:
            print('Dataset already fetched to '+self.path)
            return
        elif destination is not None and os.path.exists(destination) and all(file in os.listdir(destination) for file in self.files):
            print('Dataset already exists in '+destination)
            self.path = destination
            return

        try:
            self.path = kagglehub.dataset_download("hojjatk/mnist-dataset")
            print('Dataset downloaded to '+self.path)
            print('Dataset files: '+str(os.listdir(self.path)))
        except Exception as e:
            print(e)

        if self.path is not None and destination is not None:
            if destination is not None:
                os.makedirs(destination, exist_ok=True)
            for file in self.files:
                try:
                    shutil.copy(os.path.join(self.path, file), os.path.join(destination, file))
                except Exception as e:
                    print(e)
            if len(os.listdir(destination)) == len(self.files):
                print('Dataset copied to '+destination)
                self.path = destination
            else:
                print('Something went wrong copying the dataset to '+destination)
        return

    def load_dataset(self):
        for file in self.files:
            file_type = 'img' if file.split('.')[0].split('-')[1] == 'images' else 'label'
            file_sep = 'train' if file.split('-')[0] == 'train' else 'test'
            data = []
            print(file+' opened')
            with open(os.path.join(self.path, file),'rb') as f:
                if file_type == 'img':
                    _ = int.from_bytes(f.read(4),byteorder='big')
                    N = int.from_bytes(f.read(4),byteorder='big')
                    rows = int.from_bytes(f.read(4),byteorder='big')
                    cols = int.from_bytes(f.read(4),byteorder='big')
                    for _ in range(N):
                        image = []
                        for i in range(rows):
                            row = []
                            for j in range(cols):
                                row.append(int.from_bytes(f.read(1),byteorder='big'))
                            image.append(row)
                        data.append(image)
                elif file_type == 'label':
                    _ = int.from_bytes(f.read(4),byteorder='big')
                    N = int.from_bytes(f.read(4),byteorder='big')
                    for _ in range(N):
                        data.append(int.from_bytes(f.read(1),byteorder='big'))
            if data == []:
                print('Something went wrong reading '+file)
                return
            if file_sep == 'train':
                self.train_data[file_type] = data
            elif file_sep == 'test':
                self.test_data[file_type] = data
    
    def get_data(self,data_type = 'train'):
        if data_type == 'train':
            return self.train_data['img'],self.train_data['label']
        if data_type == 'test':
            return self.test_data['img'],self.test_data['label']
        return