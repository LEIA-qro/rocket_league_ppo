import subprocess
import sys
import importlib.util

def install_package(package):
    """Installs a standard pip package."""
    print(f"📦 Installing {package}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")

def ensure_cuda_pytorch():
    """Checks for CUDA support and reinstalls PyTorch if needed."""
    print("\n🔍 Checking GPU (CUDA) support for PyTorch...")
    
    needs_reinstall = False
    
    # 1. Check if torch is installed and if CUDA is available
    if importlib.util.find_spec("torch") is None:
        print("   -> PyTorch not found. Installing CUDA version...")
        needs_reinstall = True
    else:
        try:
            # We run this in a subprocess to avoid locking the library in the current memory
            result = subprocess.run(
                [sys.executable, "-c", "import torch; print(torch.cuda.is_available())"],
                capture_output=True, text=True
            )
            is_cuda = result.stdout.strip() == "True"
            
            if is_cuda:
                print("✅ PyTorch CUDA is already active and working!")
                return
            else:
                print("⚠️ PyTorch is installed, but CUDA (GPU) is NOT active.")
                needs_reinstall = True
        except Exception as e:
            print(f"   -> Error checking torch: {e}")
            needs_reinstall = True

    # 2. The Fix: Uninstall old torch and install CUDA torch
    if needs_reinstall:
        print("🔄 Switching to CUDA-enabled PyTorch (This usually downloads ~2.5GB)...")
        
        # Uninstall existing torch packages
        try:
            print("   -> Uninstalling CPU versions...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "uninstall", 
                "torch", "torchvision", "torchaudio", "-y"
            ])
        except subprocess.CalledProcessError:
            pass # It might not be installed, which is fine

        # Install CUDA 12.1 version (Best for 4090)
        print("   -> Downloading and installing PyTorch with CUDA 12.1 support...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                "torch", "torchvision", "torchaudio", 
                "--index-url", "https://download.pytorch.org/whl/cu121"
            ])
            print("✅ PyTorch CUDA successfully installed!")
            print("   (Note: You may need to restart your script/editor for changes to take effect.)")
        except subprocess.CalledProcessError:
            print("❌ Failed to install PyTorch CUDA.")

if __name__ == "__main__":
    # 1. Install the base libraries
    packages = [
        "rlgym[rl-sim]",
        "git+https://github.com/AechPro/rlgym-ppo",
        "rlgym[rl-rlviser]",
        "wandb"  # <--- Added here
    ]

    for package in packages:
        install_package(package)

    # 2. Fix PyTorch to ensure it uses the 4090
    ensure_cuda_pytorch()
        
    print("\n🎉 Environment setup complete.")