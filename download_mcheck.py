import os
import s3fs

endpoint = "https://uk1s3.embassy.ebi.ac.uk"
s3_url = (
    "s3://bia-integrator-data/"
    "S-BIAD865/fa92aee7-424d-4b12-8557-c957971f8400/"
    "fa92aee7-424d-4b12-8557-c957971f8400.zarr"
)
local_dir = "fa92aee7-424d-4b12-8557-c957971f8400.zarr"

# Anonymous S3 filesystem (EMBL-EBI public bucket) with custom endpoint
fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": endpoint})

# Ensure local directory exists
os.makedirs(local_dir, exist_ok=True)

print("Start copy ...")
# Recursively copy the entire Zarr directory from S3 to local
fs.get(s3_url, local_dir, recursive=True)  # copies all keys under the prefix
print("✅ Download complete.")

