
import csv
import matplotlib.pyplot as plt
import os
import paramiko
from mpl_toolkits.mplot3d import axes3d  # Fonction pour la 3D
from matplotlib.collections import PolyCollection
from matplotlib import colors as mcolors
import numpy as np





def master_plot(data):
    skipFirstValues = 2
    computation_times = [float(row[1]) for row in data[skipFirstValues:]]
    cuda_computation_times = [float(row[4]) for row in data[skipFirstValues:]]
    blockDim_x = [int(row[6]) for row in data[skipFirstValues:]]
    granularities = [int(row[-1]) for row in data[skipFirstValues:]]

    granularity_to_data = {}
    for g, bt, ct in zip(granularities, blockDim_x, computation_times):
        if g not in granularity_to_data:
            granularity_to_data[g] = {'blockDim_x': [], 'computation_time': []}
        granularity_to_data[g]['blockDim_x'].append(bt)
        granularity_to_data[g]['computation_time'].append(ct)

    # Tracer une courbe pour chaque valeur de granularity
    fig, ax = plt.subplots()
    for g, data in granularity_to_data.items():
        ax.plot(data['computation_time'], label=f"granularity={g}")
    ax.set_xlabel('blockDim_x')
    ax.set_ylabel('computation_time')
    ax.set_title('computation_time vs blockDim_x')
    ax.legend()
    plt.show()
    return

    # Tracer le graphique
    fig, ax = plt.subplots()
    # ax.scatter(blockDim_x, computation_times, c=granularities, cmap='viridis')
    ax.plot(computation_times)
    ax.set_xlabel('blockDim_x')
    ax.set_ylabel('computation_time')
    ax.set_title('computation_time vs blockDim_x colored by granularity')
    plt.show()



def master_plot2(data):
    data.pop(0)

    # Convertir les données en float
    for row in data:
        row[0] = float(row[0])
        row[1] = float(row[1])
        row[2] = float(row[2])
        row[3] = float(row[3])
        row[4] = int(row[4])
        row[5] = int(row[5])
        # row[6] = int(row[6])

    # Créer un dictionnaire pour stocker les données en fonction de blockDim_x et granularity
    cuda_comp_times = {}
    comp_times = {}

    for row in data:
        key = (row[4], row[5])
        if key not in cuda_comp_times:
            cuda_comp_times[key] = []
        cuda_comp_times[key].append(row[3])
        # cuda_comp_times[key].append(row[1])
        # comp_times[key].append(row[1])

    # Tracer la courbe
    skipFirstValues = 1
    for key, times in cuda_comp_times.items():
        blockDim_x, granularity = key
        plt.plot(range(len(times)-skipFirstValues), times[skipFirstValues:], label=f'blockDim_x={blockDim_x}, granularity={granularity}')

    plt.xlabel('Index')
    plt.ylabel('cuda_computation_time')
    plt.title('cuda_computation_time vs blockDim_x & granularity')
    plt.legend()
    plt.grid()
    plt.show()


def cc(arg):
    return mcolors.to_rgba(arg, alpha=0.6)

def master_plot3(data):
    data.pop(0)

    # Convertir les données en float
    for row in data:
        row[0] = float(row[0])
        row[1] = float(row[1])
        row[2] = float(row[2])
        row[3] = float(row[3])
        row[4] = int(row[4])
        row[5] = int(row[5])



    # Tableau pour les polygones
    # x = [1, 2, 3, 4]  # Points pour chaque polygone
    # y = np.linspace(0, 2*np.pi, 100)  # Création du tableau pour l'axe y
    X = row[4]
    Y = row(5)
    X, Y = np.meshgrid(X, Y)
    # Construction de chaque polygone pour les différents points de x
    z = []
    for xs in x:
        z.append(list(zip(y, xs*np.sin(y))))  # Axes (y,z)
    Z = row[3] 


    # Création de la collection de polygones
    # poly = PolyCollection(z, facecolors=[cc('r'), cc('g'), cc('b'),
    #                                     cc('y')])
    poly = PolyCollection(z, facecolors=[cc('r'), cc('g'), cc('b'),
                                        cc('y')])
    # Tracé du résultat en 3D
    # fig = plt.figure()
    # ax = fig.gca(projection='3d')  # Affichage en 3D
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.add_collection3d(poly, x, zdir='x')  # Tracé des différents polygones
    plt.title("Polygones 3D")
    ax.set_xlabel('X')
    #ax.set_xticks(x,('Un','Deux','Trois', 'Quatre'))
    ax.set_xlim3d(0, 4)  # Limites pour l'axe x
    ax.set_ylabel('Y')
    ax.set_ylim3d(0, 2*np.pi)  # Limites pour l'axe y
    ax.set_zlabel('Z')
    ax.set_zlim3d(-5, 5)  # Limites pour l'axe z
    plt.tight_layout()
    plt.show()



def master_plot4(data):
    data.pop(0)

    # Convertir les données en float
    for row in data:
        row[0] = float(row[0])
        row[1] = float(row[1])
        row[2] = float(row[2])
        row[3] = float(row[3])
        row[4] = int(row[4])
        row[5] = int(row[5])
        # row[6] = int(row[6])

    # Créer un dictionnaire pour stocker les données en fonction de blockDim_x et granularity
    cuda_comp_times = {}
    comp_times = {}

    for row in data:
        key = (row[4], row[5])
        if key not in cuda_comp_times:
            cuda_comp_times[key] = []
        cuda_comp_times[key].append(row[3])
        # cuda_comp_times[key].append(row[1])
        # comp_times[key].append(row[1])

    # Tracer la courbe
    z = []
    skipFirstValues = 1
    for key, times in cuda_comp_times.items():
        blockDim_x, granularity = key
        # plt.plot(range(len(times)-skipFirstValues), times[skipFirstValues:], label=f'blockDim_x={blockDim_x}, granularity={granularity}')
        # poly = PolyCollection(z, facecolors=[cc('r'), cc('g'), cc('b'),cc('y')])
        # z.append(times[skipFirstValues:])
        z.append(list(zip(range(len(times)-skipFirstValues), times[skipFirstValues:])))
        poly = PolyCollection(z, facecolors=[cc('r'), cc('g'), cc('b'), cc('y')])
    
    # fig = plt.figure()
    # ax = fig.gca(projection='3d')  # Affichage en 3D
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.add_collection3d(poly, x, zdir='x')  # Tracé des différents polygones
    plt.title("Polygones 3D")
    ax.set_xlabel('X')
    #ax.set_xticks(x,('Un','Deux','Trois', 'Quatre'))
    ax.set_xlim3d(0, 4)  # Limites pour l'axe x
    ax.set_ylabel('Y')
    ax.set_ylim3d(0, 2*np.pi)  # Limites pour l'axe y
    ax.set_zlabel('Z')
    ax.set_zlim3d(-5, 5)  # Limites pour l'axe z
    plt.tight_layout()
    plt.show()

with open('timings.csv', newline='') as file:
# with open('timings_filtered.csv', newline='') as file:
    csvreader = csv.reader(file)
    data = list(csvreader)
    print(data[0:3])
    # master_plot(data)
    master_plot2(data)
    # master_plot3(data)
    # master_plot4(data)

