### robustmicroforest
Updated by Mr. Minh Hien Luong (@student.chula.ac.th) and Krung Sinapiromsaran (krung.s@chula.ac.th)
Department of Mathematics and Computer Science, Faculty of Science, Chulalongkorn University

Version 1.0: 3 August 2026 \

#### Approaches to Handling Imbalanced Datasets in Machine Learning

##### Latest news
1. Core modules uploaded including implementations for `dt.py`, `rf.py`, `rmdt.py`, and `rfqp.py`.
2. A Table of Contents is added for easy navigation.

##### Introduction
In machine learning, imbalanced datasets pose a significant challenge because normal data points tend to dominate, making it difficult to accurately classify the minority class. `robustmicroforest` provides approaches to handling imbalanced datasets in machine learning. By utilizing custom tree-based algorithms and robust micro-forest architectures, this package aims to improve predictive performance on highly skewed data.

#### Citation
If you use this package in your research, please consider citing these papers.

BibTex for the package:
```
@inproceedings{changsakul2021mass,
  title={Mass-ratio-variance based Outlier Factor},
  author={Changsakul, Phichapop and Boonsiri, Somjai and Sinapiromsaran, Krung},
  booktitle={2021 18th International Joint Conference on Computer Science and Software Engineering (JCSSE)},
  pages={1--5},
  year={2021},
  organization={IEEE}
}
@article{boonchuay2017decision,
  title={Decision tree induction based on minority entropy for the class imbalance problem},
  author={Boonchuay, Kesinee and Sinapiromsaran, Krung and Lursinsap, Chidchanok},
  journal={Pattern Analysis and Applications},
  volume={20},
  number={3},
  pages={769--782},
  year={2017},
  publisher={Springer}
}
@article{homjandee2021random,
  title={A Random Forest with Minority Condensation and Decision Trees for Class Imbalanced Problems},
  author={Homjandee, Suvaporn and Sinapiromsaran, Krung},
  journal={WSEAS TRANSACTIONS ON SYSTEMS AND CONTROL},
  volume={16},
  pages={502--507},
  year={2021}
}
@inproceedings{jitpakdeebodin2023random,
  title={Random forest algorithm using quartile-pattern bootstrapping for a class imbalanced problem},
  author={Jitpakdeebodin, Worawit and Sinapiromsaran, Krung},
  booktitle={Proceedings of the 2023 5th International Conference on Image, Video and Signal Processing},
  pages={191--196},
  year={2023}
}

```

#### Installation
Currently, you can use the package by cloning this repository to your local machine:
```bash
git clone https://github.com/shaneluongbkk/robustmicroforest.git
cd robustmicroforest
```
```
pip install pymof
pip install imbalanced-learn
```

**Required Dependencies**:
- Python >= 3.12
- numpy >= 2.5.1
- pandas >= 3.0.5
- scipy >= 1.18.0
- scikit-learn >= 1.9.0
- matplotlib >= 3.11.1

#### Documentation
##### Table of Contents
1. [Decision Tree (DT)](#DT)
2. [Random Forest (RF)](#RF)
3. [Random Forest with Minority Condensation and Decision Trees (RMDT)](#RMDT)
4. [Random forest algorithm using quartile-pattern bootstrapping (RFQP)](#RFQP)

---
