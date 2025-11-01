#!/bin/bash
#SBATCH --job-name=deepfake_binary_train
#SBATCH --output=logs/slurm_out_%j.txt
#SBATCH --error=logs/slurm_err_%j.txt
#SBATCH --time=1-23:59:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --partition=gpupart_p100
#SBATCH --gres=gpu:1

# ==================== ENVIRONMENT SETUP ====================

echo "=========================================="
echo "DEEPFAKE DETECTION TRAINING JOB"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=========================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load necessary modules (ADJUST THESE BASED ON YOUR SYSTEM)
# Uncomment and modify the following lines based on your cluster setup
# module load cuda/11.8
# module load cudnn/8.6.0
# module load python/3.10

# If using Anaconda/Miniconda
# module load anaconda/2023.03
# source activate deepfake_env  # Replace with your environment name

# ==================== SYSTEM INFORMATION ====================

echo ""
echo "=========================================="
echo "SYSTEM INFORMATION"
echo "=========================================="

# Check Python version
python3 --version

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "GPU Information:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    echo ""
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found!"
fi

# Check PyTorch installation
echo ""
echo "Checking PyTorch installation..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# # ==================== DIRECTORY SETUP ====================

# echo ""
# echo "=========================================="
# echo "DIRECTORY VERIFICATION"
# echo "=========================================="

# # Verify required directories exist
# if [ ! -d "./Output/Merged_Features" ]; then
#     echo "ERROR: Merged_Features directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# if [ ! -d "./Output/Images" ]; then
#     echo "ERROR: Images directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# echo "✓ Output/Merged_Features found"
# echo "✓ Output/Images found"

# # Count available data
# echo ""
# echo "Data Statistics:"
# for folder in original Face2Face FaceShifter FaceSwap NeuralTextures; do
#     if [ -f "./Output/Merged_Features/${folder}_merged_features.csv" ]; then
#         lines=$(wc -l < "./Output/Merged_Features/${folder}_merged_features.csv")
#         echo "  $folder: $((lines - 1)) samples"
#     else
#         echo "  $folder: NOT FOUND"
#     fi
# done

# # Create output directory for this run
# RUN_DIR="./Output/run_${SLURM_JOB_ID}"
# mkdir -p "$RUN_DIR"
# echo ""
# echo "Run directory: $RUN_DIR"

# ==================== RESOURCE LIMITS ====================

# Set memory limits to prevent OOM
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# PyTorch settings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

echo ""
echo "=========================================="
echo "RESOURCE ALLOCATION"
echo "=========================================="
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE MB"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"

# ==================== TRAINING EXECUTION ====================

echo ""
echo "=========================================="
echo "STARTING TRAINING"
echo "=========================================="
echo ""

# Run training with unbuffered output
python3 -u #!/bin/bash
#SBATCH --job-name=deepfake_binary_train
#SBATCH --output=logs/slurm_out_%j.txt
#SBATCH --error=logs/slurm_err_%j.txt
#SBATCH --time=1-23:59:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --partition=gpupart_p100
#SBATCH --gres=gpu:1

# ==================== ENVIRONMENT SETUP ====================

echo "=========================================="
echo "DEEPFAKE DETECTION TRAINING JOB"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=========================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load necessary modules (ADJUST THESE BASED ON YOUR SYSTEM)
# Uncomment and modify the following lines based on your cluster setup
# module load cuda/11.8
# module load cudnn/8.6.0
# module load python/3.10

# If using Anaconda/Miniconda
# module load anaconda/2023.03
# source activate deepfake_env  # Replace with your environment name

# ==================== SYSTEM INFORMATION ====================

echo ""
echo "=========================================="
echo "SYSTEM INFORMATION"
echo "=========================================="

# Check Python version
python3 --version

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "GPU Information:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    echo ""
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found!"
fi

# Check PyTorch installation
echo ""
echo "Checking PyTorch installation..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# # ==================== DIRECTORY SETUP ====================

# echo ""
# echo "=========================================="
# echo "DIRECTORY VERIFICATION"
# echo "=========================================="

# # Verify required directories exist
# if [ ! -d "./Output/Merged_Features" ]; then
#     echo "ERROR: Merged_Features directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# if [ ! -d "./Output/Images" ]; then
#     echo "ERROR: Images directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# echo "✓ Output/Merged_Features found"
# echo "✓ Output/Images found"

# # Count available data
# echo ""
# echo "Data Statistics:"
# for folder in original Face2Face FaceShifter FaceSwap NeuralTextures; do
#     if [ -f "./Output/Merged_Features/${folder}_merged_features.csv" ]; then
#         lines=$(wc -l < "./Output/Merged_Features/${folder}_merged_features.csv")
#         echo "  $folder: $((lines - 1)) samples"
#     else
#         echo "  $folder: NOT FOUND"
#     fi
# done

# # Create output directory for this run
# RUN_DIR="./Output/run_${SLURM_JOB_ID}"
# mkdir -p "$RUN_DIR"
# echo ""
# echo "Run directory: $RUN_DIR"

# ==================== RESOURCE LIMITS ====================

# Set memory limits to prevent OOM
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# PyTorch settings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

echo ""
echo "=========================================="
echo "RESOURCE ALLOCATION"
echo "=========================================="
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE MB"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"

# ==================== TRAINING EXECUTION ====================

echo ""
echo "=========================================="
echo "STARTING TRAINING"
echo "=========================================="
echo ""

# Run training with unbuffered output
python3 -u #!/bin/bash
#SBATCH --job-name=deepfake_binary_train
#SBATCH --output=logs/slurm_out_%j.txt
#SBATCH --error=logs/slurm_err_%j.txt
#SBATCH --time=1-23:59:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --partition=gpupart_p100
#SBATCH --gres=gpu:1

# ==================== ENVIRONMENT SETUP ====================

echo "=========================================="
echo "DEEPFAKE DETECTION TRAINING JOB"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=========================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load necessary modules (ADJUST THESE BASED ON YOUR SYSTEM)
# Uncomment and modify the following lines based on your cluster setup
# module load cuda/11.8
# module load cudnn/8.6.0
# module load python/3.10

# If using Anaconda/Miniconda
# module load anaconda/2023.03
# source activate deepfake_env  # Replace with your environment name

# ==================== SYSTEM INFORMATION ====================

echo ""
echo "=========================================="
echo "SYSTEM INFORMATION"
echo "=========================================="

# Check Python version
python3 --version

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "GPU Information:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    echo ""
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found!"
fi

# Check PyTorch installation
echo ""
echo "Checking PyTorch installation..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# # ==================== DIRECTORY SETUP ====================

# echo ""
# echo "=========================================="
# echo "DIRECTORY VERIFICATION"
# echo "=========================================="

# # Verify required directories exist
# if [ ! -d "./Output/Merged_Features" ]; then
#     echo "ERROR: Merged_Features directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# if [ ! -d "./Output/Images" ]; then
#     echo "ERROR: Images directory not found!"
#     echo "Please run DataPreprocessing.py first."
#     exit 1
# fi

# echo "✓ Output/Merged_Features found"
# echo "✓ Output/Images found"

# # Count available data
# echo ""
# echo "Data Statistics:"
# for folder in original Face2Face FaceShifter FaceSwap NeuralTextures; do
#     if [ -f "./Output/Merged_Features/${folder}_merged_features.csv" ]; then
#         lines=$(wc -l < "./Output/Merged_Features/${folder}_merged_features.csv")
#         echo "  $folder: $((lines - 1)) samples"
#     else
#         echo "  $folder: NOT FOUND"
#     fi
# done

# # Create output directory for this run
# RUN_DIR="./Output/run_${SLURM_JOB_ID}"
# mkdir -p "$RUN_DIR"
# echo ""
# echo "Run directory: $RUN_DIR"

# ==================== RESOURCE LIMITS ====================

# Set memory limits to prevent OOM
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# PyTorch settings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

echo ""
echo "=========================================="
echo "RESOURCE ALLOCATION"
echo "=========================================="
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE MB"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"

# ==================== TRAINING EXECUTION ====================

echo ""
echo "=========================================="
echo "STARTING TRAINING"
echo "=========================================="
echo ""

# Run training with unbuffered output
python3 -u Updated_MultiDomain_Model.py 2>&1 | tee "Updated_MultiDomain_Training_Log.txt"

# # Capture exit code
# EXIT_CODE=${PIPESTATUS[0]}

# # ==================== POST-TRAINING ====================

# echo ""
# echo "=========================================="
# echo "TRAINING COMPLETED"
# echo "=========================================="
# echo "Exit code: $EXIT_CODE"
# echo "End Time: $(date)"

# # Copy outputs to run directory
# if [ -f "./Output/best_binary_model_weights.pth" ]; then
#     cp ./Output/best_binary_model_weights.pth "$RUN_DIR/"
#     cp ./Output/preprocessing_objects.pkl "$RUN_DIR/"
#     cp ./Output/*.png "$RUN_DIR/" 2>/dev/null
#     echo "✓ Outputs copied to $RUN_DIR"
# fi

# Display final GPU status
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "Final GPU Status:"
    nvidia-smi
fi

# # Calculate runtime
# if [ -n "$SLURM_JOB_ID" ]; then
#     echo ""
#     echo "Job Statistics:"
#     sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# fi

echo ""
echo "=========================================="
echo "JOB FINISHED"
echo "=========================================="

# exit $EXIT_CODE 2>&1 | tee "Combination_Training_Log.txt"

# # Capture exit code
# EXIT_CODE=${PIPESTATUS[0]}

# # ==================== POST-TRAINING ====================

# echo ""
# echo "=========================================="
# echo "TRAINING COMPLETED"
# echo "=========================================="
# echo "Exit code: $EXIT_CODE"
# echo "End Time: $(date)"

# # Copy outputs to run directory
# if [ -f "./Output/best_binary_model_weights.pth" ]; then
#     cp ./Output/best_binary_model_weights.pth "$RUN_DIR/"
#     cp ./Output/preprocessing_objects.pkl "$RUN_DIR/"
#     cp ./Output/*.png "$RUN_DIR/" 2>/dev/null
#     echo "✓ Outputs copied to $RUN_DIR"
# fi

# Display final GPU status
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "Final GPU Status:"
    nvidia-smi
fi

# # Calculate runtime
# if [ -n "$SLURM_JOB_ID" ]; then
#     echo ""
#     echo "Job Statistics:"
#     sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# fi

echo ""
echo "=========================================="
echo "JOB FINISHED"
echo "=========================================="

# exit $EXIT_CODE 2>&1 | tee "Combination_Training_Log.txt"

# # Capture exit code
# EXIT_CODE=${PIPESTATUS[0]}

# # ==================== POST-TRAINING ====================

# echo ""
# echo "=========================================="
# echo "TRAINING COMPLETED"
# echo "=========================================="
# echo "Exit code: $EXIT_CODE"
# echo "End Time: $(date)"

# # Copy outputs to run directory
# if [ -f "./Output/best_binary_model_weights.pth" ]; then
#     cp ./Output/best_binary_model_weights.pth "$RUN_DIR/"
#     cp ./Output/preprocessing_objects.pkl "$RUN_DIR/"
#     cp ./Output/*.png "$RUN_DIR/" 2>/dev/null
#     echo "✓ Outputs copied to $RUN_DIR"
# fi

# Display final GPU status
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "Final GPU Status:"
    nvidia-smi
fi

# # Calculate runtime
# if [ -n "$SLURM_JOB_ID" ]; then
#     echo ""
#     echo "Job Statistics:"
#     sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# fi

echo ""
echo "=========================================="
echo "JOB FINISHED"
echo "=========================================="

# exit $EXIT_CODE