import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# 1. Pengaturan Awal
DATA_DIR = 'dataset' # Sesuai dengan nama folder yang kita buat
EPOCHS = 5           # Berapa kali model akan mempelajari seluruh data (bisa ditambah nanti)
BATCH_SIZE = 16      # Berapa gambar yang dihafal sekaligus dalam satu waktu

# 2. Transformasi Gambar (Menyamakan ukuran gambar)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print("Sedang memuat data gambar...")
# 3. Memuat Dataset secara Otomatis dari Folder
try:
    train_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"Berhasil menemukan kategori: {train_dataset.classes}")
except Exception as e:
    print("GAGAL: Pastikan folder 'dataset/train/asli' dan 'dataset/train/palsu' sudah ada dan berisi gambar!")
    exit()

# 4. Membangun Otak AI (Arsitektur ResNet18)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2) # Angka 2 karena kita punya 2 kategori (asli dan palsu)

# 5. Mengatur Alat Penilai dan Pengoreksi Kesalahan
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Memulai Proses Training (Sekolah untuk AI)
print("--- Mulai Proses Training ---")
for epoch in range(EPOCHS):
    model.train() # Mengubah model ke mode belajar
    running_loss = 0.0
    
    for inputs, labels in train_loader:
        optimizer.zero_grad()      # Bersihkan ingatan sebelumnya
        outputs = model(inputs)    # Model menebak gambar
        loss = criterion(outputs, labels) # Hitung seberapa jauh kesalahannya
        loss.backward()            # Pelajari letak kesalahannya
        optimizer.step()           # Perbaiki kabel-kabel di "otak" model
        
        running_loss += loss.item()
        
    rata_rata_error = running_loss / len(train_loader)
    print(f"Putaran (Epoch) {epoch+1}/{EPOCHS} selesai. Tingkat Error: {rata_rata_error:.4f}")

# 7. Menyimpan Hasil Belajar
torch.save(model.state_dict(), 'model_deepscam.pth')
print("--- Training Selesai! ---")
print("Otak AI yang sudah pintar berhasil disimpan di file 'model_deepscam.pth'")