import os
for p in ["G:/", "G:/My Drive", "G:/My Drive/School",
          "G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy",
          r"G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy"]:
    print(repr(p), "exists=", os.path.exists(p), "isdir=", os.path.isdir(p))
print("--- Izzy contents ---")
iz = "G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy"
try:
    print(os.listdir(iz))
except Exception as e:
    print("listdir failed:", repr(e))
