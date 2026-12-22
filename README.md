### Overview 

<p align="center">
  <img width="786" height="561" src="https://github.com/user-attachments/assets/39d7f47a-85ef-4136-a0e6-904fbf0776ac" />
</p>

MUDrive is a synthetic multimodal dataset designed to support research on autonomous navigation and perception in unstructured, off-road environments. Generated using a Unity3D simulation framework, the dataset contains driving sequences from seven procedurally generated environments: Dense Muddy Forest, Desert, Lakes, Normal Forest, Savanna, Taiga, and Wetlands.

Each sequence includes simulated sensor data collected from a ground vehicle equipped with five RGB cameras, LiDAR, a global navigation satellite system (GNSS) sensor, and an inertial measurement unit (IMU). The camera views include front, back, left, right, and overhead perspectives. The dataset also includes sequence metadata and timestamp information to support multimodal analysis.

MUDrive contains short-, medium-, and long-duration driving sequences. Environmental conditions include variation in terrain, vegetation, weather, and lighting. Medium- and long-duration sequences may include transitions in weather and lighting, allowing researchers to study model performance as environmental conditions change over time.

Sequence-level fault designations describe driving outcomes and conditions, including collisions, terrain-induced failures, water-related failures, and weather-associated failures. Semantic annotations were generated using the Segment Anything Model 3 (SAM3) and a manual review process.

### Dataset

MUDrive can be found on IEEE DataPort at [https://doi.org/10.21227/6vyn-cg61](https://doi.org/10.21227/6vyn-cg61).

### SAM3 Segmentation

If you want to perform the SAM3 segmentation on other offroad data, utilize the SAM3_segmentation.py script included here. You will need to download the SAM3.pt from HuggingFace by requesting permission and then downloading the pt file from here: [https://huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3). You will also need to set the MAIN_PATH and SAM3_PT_FILE path variables to point to your data source and pt files, respectively. 

### Dataset Structure

After downloading and extracting the dataset archive, navigate to the environment of interest. Each environment is organized by sequence duration: short, medium, and long. Within each duration folder, individual driving sequences are identified by unique sequence identifiers.

The seven environment folders are DenseMuddyForest, Desert, Lakes, NormalForest, Savanna, Taiga, and Wetlands.

| File or folder | Description |
|---|---|
| `FINAL/` | Root directory containing the dataset. |
| `FINAL/<environment>/` | Environment folder: `DenseMuddyForest`, `Desert`, `Lakes`, `NormalForest`, `Savanna`, `Taiga`, or `Wetlands`. |
| `<environment>/<duration>/` | Sequence-duration folder: `short`, `medium`, or `long`. |
| `<duration>/<sequence_id>/` | Individual driving sequence identified by a unique sequence ID. |
| `<sequence_id>/camera/` | RGB camera data and SAM3 annotation outputs. |
| `<sequence_id>/camera/SAM_OUT/` | SAM3 annotation outputs organized by prompt type. |
| `<sequence_id>/camera/SAM_OUT/words/` | Outputs generated using individual class-word prompts. |
| `<sequence_id>/camera/SAM_OUT/words/vis/` | Visualizations of the word-prompt annotation outputs. |
| `<sequence_id>/camera/SAM_OUT/words/label/` | Annotation labels generated using word prompts. |
| `<sequence_id>/camera/SAM_OUT/phrases/` | Outputs generated using descriptive phrase prompts. |
| `<sequence_id>/camera/SAM_OUT/phrases/vis/` | Visualizations of the phrase-prompt annotation outputs. |
| `<sequence_id>/camera/SAM_OUT/phrases/label/` | Annotation labels generated using phrase prompts. |
| `<sequence_id>/lidar/` | LiDAR point-cloud data. |
| `<sequence_id>/gnss/` | Simulated GNSS measurements. |
| `<sequence_id>/imu/` | Simulated IMU measurements. |
| `<sequence_id>/config.json` | Sequence configuration and associated metadata. |
| `<sequence_id>/uuid_timestamp.csv` | Scan identifiers and timestamp information for the sequence. |
 
