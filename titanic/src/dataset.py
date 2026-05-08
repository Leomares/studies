import os
import shutil
import kagglehub
import pandas as pd


class TitanicDataset:
    def __init__(self, backup_path='../datasets/titanic'):
        self.files = ['train.csv', 'test.csv'] # expected files in the dataset
        self.train_data = None
        self.test_data = None
        self.path = None
        self.backup_path = backup_path
    
    def fetch_dataset(self, backup = False):
        if self.backup_path is not None and os.path.isdir(self.backup_path) and all(file in os.listdir(self.backup_path) for file in self.files):
            print('Dataset already exists in '+self.backup_path)
            self.path = self.backup_path
            return
        
        try:
            self.path = kagglehub.competition_download('titanic')
            if not all(file in os.listdir(self.path) for file in self.files):
                raise Exception('Dataset files not found in the downloaded path: '+self.path)
        except Exception as e:
            print(e)
            return

        if backup and self.backup_path is not None:
            os.makedirs(self.backup_path, exist_ok=True)
            for file in self.files:
                try:
                    shutil.copy(os.path.join(self.path, file), os.path.join(self.backup_path, file))
                except Exception as e:
                    print(e)
                    return
            if len(os.listdir(self.backup_path)) == len(self.files):
                self.path = self.backup_path
            else:
                print('Something went wrong copying the dataset to '+self.backup_path)
        return


    def load_data(self):
        if self.path is None:
            print('Dataset path is not set. Please fetch the dataset first.')
            return
        
        try:
            self.train_data = pd.read_csv(os.path.join(self.path, 'train.csv'))
            self.test_data = pd.read_csv(os.path.join(self.path, 'test.csv'))
        except Exception as e:
            print(e)
            self.train_data = None
            self.test_data = None
        return 

    
    def get_data(self,type='train') -> (pd.DataFrame, pd.Series):
        """Returns pair X,y for train and test data. For test data, y will be None."""
        if self.path is None:
            print('Dataset path is not set. Please fetch the dataset first.')
            return
        
        if type == 'train':
            if self.train_data is None:
                print('Train data is not loaded. Please load the data first.')
                return None, None

            try:
                self.train_data = pd.read_csv(os.path.join(self.path, 'train.csv'))
                X = self.train_data.drop('Survived', axis=1)
                y = self.train_data['Survived']
                return X, y
            except Exception as e:
                print(e)
                return None, None
                
        elif type == 'test':
            if self.test_data is not None:
                return self.test_data
            try:
                self.test_data = pd.read_csv(os.path.join(self.path, 'test.csv'))
                X = self.test_data
                y = None
                return X, y
            except Exception as e:
                print(e)
                return None, None
        else:
            print('Invalid type specified. Please choose "train" or "test".')

        return None, None