
import os
import shutil
import stat
import time

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

processed_path = os.path.join(
    project_path, "dataset", "processed"
)

print("Processed folder:", processed_path)

def handle_permission_error(function, path, error):
    os.chmod(path, stat.S_IWRITE)
    function(path)

if not os.path.isdir(processed_path):
    print("Processed folder does not exist.")
else:
    confirmation = input(
        "Type RESET to delete generated processed images: "
    )

    if confirmation == "RESET":
        try:
            shutil.rmtree(
                processed_path,
                onexc=handle_permission_error
            )

            os.makedirs(processed_path)
            print("Processed folder reset successfully.")
            print("Original dataset was not changed.")

        except PermissionError as error:
            print("Windows is still blocking deletion.")
            print("Close programs using the folder and pause OneDrive syncing temporarily.")
            print("Error:", error)

    else:
        print("Cancelled. No files were deleted.")