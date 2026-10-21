##################################################################################################
### PLEASE only edit the program function between YOUR CODE BEGINS/ENDS HERE                   ###
##################################################################################################


########################################################
### Package dependencies /!\ DO NOT CHANGE THIS PART ###
########################################################
import subprocess
import sys
import importlib

def program(mix=None, ref=None, **kwargs):
    """
    Multimodal deconvolution using both RNA and methylation data.
    
    Args:
        mix: DataFrame of RNA mixture (genes × samples)
        ref: DataFrame of RNA reference (genes × cell_types)
        **kwargs:
            mix_met: DataFrame of methylation mixture (CpG × samples)
            ref_met: DataFrame of methylation reference (CpG × cell_types)
    
    Returns:
        DataFrame of proportions (cell_types × samples)
    """
    
    ##
    ## YOUR CODE BEGINS HERE
    ##
    
    import numpy as np
    from scipy.optimize import nnls
    from sklearn.linear_model import ElasticNet
    
    # Extract methylation data from kwargs
    mix_met = kwargs.get('mix_met', None)
    ref_met = kwargs.get('ref_met', None)

    def remove_zero_features(mix_df, ref_df):
        non_zero = (mix_df.sum(axis=1) > 0) & (ref_df.sum(axis=1) > 0)
        return mix_df.loc[non_zero], ref_df.loc[non_zero]
    
    if mix is not None and ref is not None:
        mix, ref = remove_zero_features(mix, ref)

    if mix_met is not None and ref_met is not None:
        mix_met, ref_met = remove_zero_features(mix_met, ref_met)
    
    def standardize(df): 
        mean = df.mean(axis=1)
        std = df.std(axis=1)
        std[std == 0] = 1   
        return (df.sub(mean, axis=0)).div(std, axis=0)

    if mix is not None and ref is not None:
        mix = standardize(mix)
        ref = standardize(ref)
    if mix_met is not None and ref_met is not None:
        mix_met = standardize(mix_met)
        ref_met = standardize(ref_met)

    def estimate_proportions_nnls(mix_df, ref_df): 
        idx_feat = mix_df.index.intersection(ref_df.index)
        mix_filtered = mix_df.loc[idx_feat, :].values
        ref_filtered = ref_df.loc[idx_feat, :].values
        
        n_samples = mix_filtered.shape[1]
        n_celltypes = ref_filtered.shape[1]
        
        proportions = np.zeros((n_celltypes, n_samples))
        
        for i in range(n_samples):
            # NNLS ensures non-negative coefficients
            coef, _ = nnls(ref_filtered, mix_filtered[:, i])
            
            # Normalize to sum to 1
            if coef.sum() > 0:
                coef = coef / coef.sum()
            else:
                # Fallback: equal proportions
                coef = np.ones(n_celltypes) / n_celltypes
            
            proportions[:, i] = coef
        
        return proportions 
     
    # ============================================
    # MULTIMODAL APPROACH: Combine RNA + Methylation
    # ============================================
    
  
        # 1. Get RNA-based proportions
    print("  → Estimating from RNA data...") 
    prop_rna = estimate_proportions_nnls(mix, ref)  

    # 2. Get Methylation-based proportions (if available)
    if mix_met is not None and ref_met is not None:
        print("  → Estimating from Methylation data...")
        prop_met = estimate_proportions_nnls(mix_met, ref_met)
        
        # 3. Combine predictions with weighted average
        # Methylation is often more stable for deconvolution
        # We use adaptive weighting based on reconstruction error
        
        mix_rna_filt = mix.values
        ref_rna_filt = ref.values
        recon_rna = ref_rna_filt @ prop_rna
        error_rna = np.mean((mix_rna_filt - recon_rna) ** 2)

        mix_met_filt = mix_met.values
        ref_met_filt = ref_met.values
        recon_met = ref_met_filt @ prop_met
        error_met = np.mean((mix_met_filt - recon_met) ** 2)

        eps = 1e-10
        w_rna = 1.0 / (error_rna + eps)
        w_met = 1.0 / (error_met + eps)
        total_w = w_rna + w_met
        w_rna /= total_w
        w_met /= total_w
        print(f"  → Global weights: RNA={w_rna:.3f}, Met={w_met:.3f}")

        final_prop = w_rna * prop_rna + w_met * prop_met
        final_prop = final_prop / final_prop.sum(axis=0, keepdims=True)
    else:
        print("  → Methylation data not available, using RNA only")
        final_prop = prop_rna


        # Convert to DataFrame with proper labels
    prop_df = pandas.DataFrame(
        final_prop,
        index=ref.columns,  # Cell types
        columns=mix.columns  # Sample IDs
    )
        
    return prop_df

  ##
  ## YOUR CODE ENDS HERE
  ##


# Install and import each package
def install_and_import_packages(required_packages):
  for package in required_packages:
      try:
          globals()[package] = importlib.import_module(package)
      except ImportError:
          print('impossible to import, installing packages',package)
          package_to_install = 'scikit-learn' if package == 'sklearn' else package
          subprocess.check_call([sys.executable, "-m", "pip", "install", package_to_install])
          globals()[package] = importlib.import_module(package)




# Install and import each package
def install_and_import_packages(required_packages):
    def try_pip_install(package_name):
      """Try pip install; detect externally-managed-environment error."""
      try:
          subprocess.check_call(
              [sys.executable, "-m", "pip", "install", package_name]
          )
          return True
      except subprocess.CalledProcessError as e:
          if "externally-managed-environment" in str(e):
              return False  # pip blocked by PEP 668
          raise  # real error unrelated to PEP 668
  

    def try_conda_install(package_name):
        """Attempt conda install."""
        try:
            subprocess.check_call(["conda", "install", "-y", package_name])
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    for package in required_packages:
        try:
            globals()[package] = importlib.import_module(package)
        except ImportError:
            print('impossible to import, installing packages',package)
            package_to_install = 'scikit-learn' if package == 'sklearn' else package
            pip_ok = try_pip_install(package_to_install)

            if pip_ok:
              globals()[package] = importlib.import_module(package)
              continue

            # Pip failed due to externally-managed environment (Debian, Conda etc.)
            print("⛔ pip installation blocked by externally-managed environment.")
            print(f"➡️ Trying conda install: {package_to_install}")

            conda_ok = try_conda_install(package_to_install)

            if conda_ok:
                globals()[package] = importlib.import_module(package)
                continue
            print(f"Unable to install package {package_to_install} automatically.")

def validate_pred(pred, nb_samples=None, nb_cells=None, col_names=None):
    error_status = 0  # 0 means no errors, 1 means "Fatal errors" and 2 means "Warning"
    error_informations = ''

    # Ensure that all sum of cells proportion approximately equal 1
    if not numpy.allclose(numpy.sum(pred, axis=0), 1):
        msg = "The prediction matrix does not respect the laws of proportions: the sum of each column should be equal to 1\n"
        error_informations += msg
        error_status = 2

    # Ensure that the prediction has the correct names
    if not set(col_names) == set(pred.index):
        msg = f"The row names in the prediction matrix should match: {col_names}\n"
        error_informations += msg
        error_status = 2

    # Ensure that the prediction returns the correct number of samples and number of cells
    if pred.shape != (nb_cells, nb_samples):
        msg = f'The prediction matrix has the dimension: {pred.shape} whereas the dimension: {(nb_cells, nb_samples)} is expected\n'
        error_informations += msg
        error_status = 1

    if error_status == 1:
        # The error is blocking and should therefore stop the execution
        raise ValueError(error_informations)
    if error_status == 2:
        print("Warning:")
        print(error_informations)


##############################################################
### Generate a prediction file /!\ DO NOT CHANGE THIS PART ###
##############################################################

# List of required packages
required_packages = [
  "numpy",
  "pandas",
  "zipfile",
  "inspect",
  "h5py",
  "scipy",
  "sklearn"
]
install_and_import_packages(required_packages)

import os
import attachement.data_processing as dp


dir_name = "data"+os.sep

datasets_list = [filename for filename in os.listdir(dir_name) if filename.startswith("mixes")]

ref_file = os.path.join(dir_name, "reference_pdac.h5")
reference_data = dp.read_hdf5(ref_file)


predi_dic = {}
for dataset_name in datasets_list :

    file= os.path.join(dir_name,dataset_name)
    mixes_data = dp.read_hdf5(file)

    print(f"generating prediction for dataset: {dataset_name}")

    # mix_rna = extract_data_element(mixes_data,file, 'mix_rna') 
    # mix_met = extract_data_element(mixes_data,file, 'mix_met')
    cleaned_name=dataset_name.replace("mixes_", "").removesuffix(".h5")

    pred_prop = program(mixes_data["mix_rna"], reference_data["ref_bulkRNA"], mix_met=mixes_data["mix_met"], ref_met=reference_data["ref_met"]   )
    # validate_pred(pred_prop, nb_samples=mix_rna.shape[1], nb_cells=ref_bulkRNA.shape[1], col_names=ref_bulkRNA.columns)
    predi_dic[cleaned_name] = pred_prop

############################### 
### Code submission mode

# we generate a zip file with the 'program' source code

if not os.path.exists("submissions"):
    os.makedirs("submissions")

# we save the source code as a Python file named 'program.py':
with open(os.path.join("submissions", "program.py"), 'w') as f:
    f.write(inspect.getsource(program))

date_suffix = pandas.Timestamp.now().strftime("%Y_%m_%d_%H_%M_%S")




# we create the associated zip file:
zip_program = os.path.join("submissions", f"program_{date_suffix}.zip")
with zipfile.ZipFile(zip_program, 'w') as zipf:
    zipf.write(os.path.join("submissions", "program.py"), arcname="program.py")


def zipdir(path, ziph):
    # ziph is zipfile handle
    for root, dirs, files in os.walk(path):
        for file in files:
            ziph.write(os.path.join(root, file), 
                       os.path.relpath(os.path.join(root, file), 
                                       os.path.join(path, '..')))
if os.path.exists("attachement"):
    with zipfile.ZipFile(zip_program, 'a', zipfile.ZIP_DEFLATED) as zipf:
        zipdir('attachement/', zipf)


print(zip_program)

###############################


# Generate a zip file with the prediction
if not os.path.exists("submissions"):
    os.makedirs("submissions")

prediction_name = "prediction.h5"

dp.write_hdf5(os.path.join("submissions", prediction_name),predi_dic)



# Create the associated zip file:
zip_results = os.path.join("submissions", f"results_{date_suffix}.zip")
with zipfile.ZipFile(zip_results, 'w') as zipf:
    zipf.write(os.path.join("submissions", prediction_name), arcname=prediction_name)

print(zip_results)

