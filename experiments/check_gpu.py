import torch
import time


def check_gpu():

    print(torch.__version__)

    # Afficher la version CUDA
   
    print(f"CUDA Version: {torch.version.cuda}")

    # Vérifier si CUDA est disponible
    print(torch.cuda.is_available())
   
    # Si CUDA est disponible :
    if torch.cuda.is_available():
        print("CUDA is available. Using GPU.")
        #   Afficher le nombre de GPU
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        #   Afficher le nom du GPU
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        #   Afficher sa capacité de calcul
        print(f"GPU Compute Capability: {torch.cuda.get_device_capability(0)}")
        #   Afficher la mémoire totale en Gio
        print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} Gio")
        #   Afficher les architectures supportées
        print(f"Supported Architectures: {torch.cuda.get_arch_list()}")

    # Sinon :
    else:
        print("CUDA is not available. Using CPU.")
    #   Afficher un message indiquant
    #   que le CPU sera utilisé

   
def test_tensor_operations():
    """Test tensor operations on CPU and GPU."""

    # Create matrices A and B
    A = torch.rand(3,4, device = "cpu" )
    B = torch.rand(4, 2, device = "cpu" )

    # Display shapes and devices
    print(f"Matrix A shape: {A.shape}, device: {A.device}")
    print(f"Matrix B shape: {B.shape}, device {B.device}")
    # Matrix multiplication on CPU
    C_cpu = torch.matmul(A, B)
    print(f"CPU result:\n{C_cpu}")
    print(f"CPU result shape: {C_cpu.shape}")
    # Check CUDA availability
    if torch.cuda.is_available():

    # Transfer matrices to GPU
        A_gpu = A.to("cuda")
        B_gpu = B.to("cuda")
    # Matrix multiplication on GPU
        C_gpu = torch.matmul(A_gpu, B_gpu)
    # Transfer result back to CPU
        C_gpu_on_cpu = C_gpu.to("cpu")
        print(f"GPU result:\n{C_gpu}")
        print(f"GPU result shape: {C_gpu.shape}")
        print(f"GPU result device: {C_gpu.device}")
    # Compare results
        if torch.allclose(C_cpu, C_gpu_on_cpu, atol=1e-5):
            print("CPU and GPU results are numerically close.")
        else:
            print("CPU and GPU results differ.")

def benchmark_matmul(size, device, iterations=20):
    """Measure average matrix multiplication time."""

    # Create two random matrices on the selected device
    A = torch.rand((size, size), device=device, dtype=torch.float32)
    B = torch.rand((size, size), device=device, dtype=torch.float32)
    # Warm-up: 5 iterations
    for _ in range(5):
        C = torch.matmul(A, B)
    # Synchronize if using CUDA
    if device == "cuda":
        torch.cuda.synchronize()
    # Start timer
    start_time = time.perf_counter()
    # Perform matrix multiplication 20 times
    for _ in range(iterations):
        C = torch.matmul(A, B)
    # Synchronize if using CUDA
    if device == "cuda":
        torch.cuda.synchronize()

    # Stop timer
    end_time = time.perf_counter()

    # Calculate average execution time in milliseconds
    avg_time = (end_time - start_time) / iterations * 1000

    # Return average execution time
    return avg_time
def analyze_gpu_memory():
    """Analyze GPU memory allocation and caching."""

    # Check CUDA availability
    if torch.cuda.is_available():

    # Clear unused cache
        torch.cuda.empty_cache()
    # Reset peak memory statistics
        torch.cuda.reset_peak_memory_stats()
    # Display initial memory
        print(f"Initial GPU memory allocated: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"Initial GPU memory reserved: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")
    # Create a 4096 x 4096 float32 tensor on GPU
        tensor = torch.rand((4094,4094), device = "cuda" , dtype = torch.float32)
    # Display allocated and reserved memory
        print(f"GPU memory allocated after tensor creation: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"GPU memory reserved after tensor creation: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")

    # Delete the tensor
        del tensor
        torch.cuda.empty_cache()

    # Display memory again
        print(f"GPU memory allocated after tensor deletion: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
    # Clear unused cache
        torch.cuda.empty_cache()
    # Display final memory
        print(f"Final GPU memory allocated: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")

if __name__ == "__main__":
    check_gpu()
    test_tensor_operations()
    sizes = [128, 256, 512, 1024, 2048]
    if torch.cuda.is_available():
        for size in sizes:
            # Calculate CPU time
            cpu_time = benchmark_matmul(size, device="cpu")
            # Calculate GPU time
            gpu_time = benchmark_matmul(size, device="cuda")
            # Calculate speedup
            speedup = cpu_time / gpu_time if gpu_time != 0 else float('inf')
            # Display results
            print(f"Size: {size}x{size}")
            print(f"CPU Time: {cpu_time:.2f} ms")
            print(f"GPU Time: {gpu_time:.2f} ms")
            print(f"Speedup: {speedup:.2f}x")
            print("-" * 40)
    analyze_gpu_memory()