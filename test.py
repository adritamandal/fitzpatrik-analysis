import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import accuracy_score
from torchvision import models
from sklearn.metrics import balanced_accuracy_score, f1_score


class Fitzpatrick17kDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_path ="data/finalfitz17k/"+self.data_frame.iloc[idx]['md5hash']+".jpg"
        # print(img_path)
        image = Image.open(img_path).convert('RGB')
        label = self.data_frame.iloc[idx]['binary_label']  # Assuming label column is correctly set
        if self.transform:
            image = self.transform(image)
        return image, label

# Define transforms for test data
data_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_model(model_path):
    model_ft = models.resnet18(pretrained=True)
    num_ftrs = model_ft.fc.in_features
    # Modify the final layer to match the number of classes in the dataset
    model_ft.fc = nn.Linear(num_ftrs,2)

    device = 'cpu'#torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #model_ft = model_ft.to(device)
    
    #model = model_ft.load(model_path, map_location=torch.device('cpu'))  # Load model on CPU
    model_ft.load_state_dict(torch.load(model_path))
    #model.load_state_dict(torch.load(PATH))
    return model_ft #.to(device)

def load_test_data(test_file):
    test_data = pd.read_csv(test_file)
    return test_data

def preprocess_data(data):
    # Example preprocessing steps (if needed)
    # Ensure your preprocessing matches what was done during training
    return data  # No preprocessing in this example

def predict(model, test_loader):
    #model.eval()  # Set model to evaluation mode
    predictions = []
    actual_labels = []
    for images, lbl in test_loader:
        with torch.no_grad():
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)  # Assuming classification task
            predictions.extend(predicted.tolist())
            actual_labels.extend(lbl.tolist())
    return predictions, actual_labels

def evaluate_model(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    print(f'Accuracy on test set: {accuracy}')

def main():
    # Paths and parameters
    model_path ='models/resnet18_finetuned_fitzpatrick17k_dark_224_binary.pth'
    test_file = 'splits_csv/pale/test_0_data.csv'
    root_dir = 'data/finalfitz17k'  # Directory containing images

    # Load model
    model = load_model(model_path)
    print(model)
   

    # Create dataset and dataloader
    #test_dataset = Fitzpatrick17kDataset(csv_file=test_file, root_dir=root_dir, transform=data_transforms)
    
    test_dataset =  Fitzpatrick17kDataset(csv_file=test_file, transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    

    # Make predictions
    predictions, actual_labels = predict(model, test_loader)
    f1 = f1_score(actual_labels , predictions,average='macro')
    bacc = balanced_accuracy_score(actual_labels, predictions)
    
    # Example: If you have y_true (actual labels), you can evaluate the model
    # y_true = test_data['actual_labels_column'].values  # Replace with actual labels column
    # evaluate_model(y_true, predictions)

    # Example: Print predictions
    print(f1,bacc)

if __name__ == '__main__':
    main()

