"""Entraîner : python run.py ; inspecter : python run.py --image photo.png --categorie metal_nut."""
import argparse
import copy
import csv
import hashlib
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
DEBUT = time.perf_counter()
RACINE = Path(__file__).resolve().parent
# Réutiliser l'installation CUDA locale si elle existe ; le ZIP fonctionne sans ce dossier.
cuda_local = RACINE.parent / '.tools/torch_cuda'
if cuda_local.is_dir() and '--cpu' not in sys.argv:
    sys.path.insert(0, str(cuda_local))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'imds_matplotlib'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import roc_curve
import anomalies as a

GRAINE = 20261207


def ecrire_csv(chemin, lignes):
    with chemin.open('w', newline='', encoding='utf-8-sig') as fichier:
        table = csv.DictWriter(fichier, fieldnames=list(lignes[0]))
        table.writeheader()
        table.writerows(lignes)


def controles():
    assert a.roc_auc_score([0, 0, 1, 1], [1, 3, 3, 4]) == .875
    assert a.intersection_union(np.array([1, 1, 0], bool), np.array([0, 1, 1], bool)) == 1/3
    assert a.scores_image(np.arange(100).reshape(10, 10), np.ones((10, 10), bool))['top1'] == 99
    seuils, pixel = a.calibrer([(np.zeros((2, 2)), np.ones((2, 2), bool)),
                              (np.ones((2, 2)), np.ones((2, 2), bool))])
    assert seuils['maximum'] == pixel == 1 and not (1 > pixel)
    constante = np.full((224, 224, 3), .5, np.float32)
    assert np.max(np.abs(a.gabor(constante)[:, 6:])) < 1e-6
    image = np.arange(64).reshape(8, 8).astype(float)
    assert np.array_equal(a.transformer(image, 0, np.array([3.5, 3.5])), image)


def choisir_cas(categorie, predictions):
    # Montrer un exemple ordinaire et une limite, sans choisir seulement les succès visuels.
    methode = 'classique' if categorie == 'grid' else 'ia'
    defauts = [r for r in predictions if (r['categorie'], r['methode'], r['agregation'], int(r['defaut']))
               == (categorie, methode, 'maximum', 1)]
    positifs = [r for r in defauts if int(r['decision'])]
    difficile = min(positifs or defauts, key=lambda r: (float(r['iou']), r['image']))
    return [min(r['image'] for r in defauts), difficile['image']]


def dessiner_cas(pdf, categorie, cas):
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout='constrained')
    for i, exemple in enumerate(cas):
        chemin, image, masque, cartes, seuils, decisions = exemple
        axes[i, 0].imshow(image)
        axes[i, 0].contour(masque, levels=[.5], colors='red', linewidths=.7)
        axes[i, 0].set_title(chemin.parent.name + '/' + chemin.name, fontsize=13)
        for j, methode in enumerate(('classique', 'ia'), 1):
            carte = cartes[methode]
            prediction = carte > seuils[methode]
            axes[i, j].imshow(carte, cmap='inferno')
            if prediction.any() and not prediction.all():
                axes[i, j].contour(prediction, levels=[.5], colors='cyan', linewidths=.7)
            axes[i, j].contour(masque, levels=[.5], colors='white', linewidths=.7)
            nom = ('Périodique' if categorie == 'grid' else 'Gabor aligné') if methode == 'classique' else 'IA'
            alerte = 'alerte' if decisions[methode] else 'sans alerte'
            axes[i, j].set_title(f'{nom} : {alerte}\nIoU = {a.intersection_union(prediction, masque):.3f}', fontsize=13)
        for axe in axes[i]:
            axe.axis('off')
    fig.suptitle(categorie + ' : premier défaut et cas difficile ; échelles propres')
    pdf.savefig(fig)
    plt.close(fig)


def dessiner_bilan(pdf, predictions, modeles):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for axe, categorie in zip(axes, ('grid', 'metal_nut')):
        for methode, couleur in [('classique', '#ad611c'), ('ia', '#147d80')]:
            for agregation, style in [('maximum', '-'), ('top1', '--')]:
                lignes = [r for r in predictions if (r['categorie'], r['methode'], r['agregation']) == (categorie, methode, agregation)]
                faux, vrais, _ = roc_curve([r['defaut'] for r in lignes], [r['score'] for r in lignes])
                axe.plot(faux, vrais, style, color=couleur, label=methode + ' / ' + agregation)
        axe.plot([0, 1], [0, 1], ':', color='gray')
        axe.set(title=categorie, xlabel='Taux de fausses alertes', ylabel='Rappel')
        axe.legend(fontsize=8)
        axe.grid(alpha=.2)
    pdf.savefig(fig)
    plt.close(fig)
    fig, axe = plt.subplots(figsize=(7, 2.7), layout='constrained')
    for categorie, modele in modeles.items():
        courbe = modele['ia']['courbe']
        axe.semilogy([p['epoque'] for p in courbe], [p['perte'] for p in courbe], label=categorie)
    axe.set(xlabel='Époque', ylabel='Perte à marge', title='Apprentissage sain / perturbations synthétiques')
    axe.legend()
    axe.grid(alpha=.2)
    pdf.savefig(fig)
    plt.close(fig)


def analyser_image(args, reseau, appareil, sortie):
    if args.categorie is None:
        raise ValueError('Préciser --categorie grid ou --categorie metal_nut.')
    modele = torch.load(sortie / 'modeles.pt', map_location='cpu', weights_only=True)[args.categorie]
    classique = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in modele['classique'].items()}
    ia = a.construire_ia(appareil)
    ia.load_state_dict(modele['ia']['poids'])
    ia.eval()
    image = a.lire_image(args.image)
    cartes = {'classique': a.carte_classique(a.lire_image(args.image, 448 if 'periode' in classique else 224), classique),
              'ia': a.carte_ia(a.lire_image(args.image, 448), reseau, appareil, ia)}
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout='constrained')
    lignes = []
    for i, (methode, (carte, zone)) in enumerate(cartes.items()):
        score = a.scores_image(carte, zone)[args.score]
        seuil = modele[methode + '_seuils'][args.score]
        decision = int(score > seuil)
        lignes.append(dict(methode=methode, agregation=args.score, score=score, seuil=seuil, decision=decision))
        carte = a.redimensionner(carte, 224)
        axes[i, 0].imshow(image)
        axes[i, 1].imshow(carte, cmap='inferno')
        axes[i, 2].imshow(carte > modele[methode + '_pixel'], cmap='gray', vmin=0, vmax=1)
        titre = 'Défaut signalé' if decision else 'Aucune alerte'
        for axe, nom in zip(axes[i], [methode + ' : ' + titre, 'Score local (échelle propre)', 'Pixels signalés en blanc']):
            axe.set_title(nom, fontsize=10)
            axe.axis('off')
        print(f'{methode} : {titre} ; score {score:.5f}, seuil {seuil:.5f}', flush=True)
    fig.suptitle(args.image.name + ' — ' + args.categorie)
    fig.savefig(sortie / 'analyse_image.pdf')
    plt.close(fig)
    ecrire_csv(sortie / 'analyse_image.csv', lignes)


def main():
    donnees = RACINE / 'data'
    if not donnees.exists() and (RACINE.parent / 'data').exists():
        donnees = RACINE.parent / 'data'
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--data', type=Path, default=donnees)
    options.add_argument('--cpu', action='store_true')
    options.add_argument('--image', type=Path)
    options.add_argument('--categorie', choices=['grid', 'metal_nut'])
    options.add_argument('--score', choices=['maximum', 'top1'], default='maximum')
    args = options.parse_args()
    hasard = np.random.default_rng(GRAINE)
    etat_numpy = copy.deepcopy(hasard.bit_generator.state)
    torch.manual_seed(GRAINE)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    etat_torch = torch.get_rng_state()
    appareil = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    etat_cuda = torch.cuda.get_rng_state() if appareil == 'cuda' else None
    controles()
    cache = RACINE / 'poids'
    ancien_cache = RACINE.parent / 'downloads/torch'
    if (ancien_cache / 'checkpoints/wide_resnet50_2-95faca4d.pth').exists():
        cache = ancien_cache
    reseau = a.charger_reseau(appareil, cache)
    sortie = RACINE / 'resultats'
    sortie.mkdir(exist_ok=True)
    if args.image:
        analyser_image(args, reseau, appareil, sortie)
        return
    predictions, mesures, partitions, illustrations, modeles = [], [], [], {}, {}
    for categorie in ('grid', 'metal_nut'):
        hasard.bit_generator.state = copy.deepcopy(etat_numpy)
        apprentissage, calibration, test = a.separer(args.data / categorie, hasard)
        assert not set(apprentissage) & set(calibration)
        assert not set(apprentissage + calibration) & set(test)
        for role, chemins in [('apprentissage', apprentissage), ('calibration', calibration), ('test', test)]:
            partitions.extend(dict(categorie=categorie, role=role, image=p.relative_to(args.data).as_posix()) for p in chemins)
        defauts = [p for p in test if p.parent.name != 'good']
        cas = {p: [p, a.lire_image(p), a.lire_masque(p), {}, {}, {}] for p in defauts}
        modeles[categorie] = {}
        methodes = ('classique', 'temoin_global', 'ia')
        for methode in methodes:
            debut = time.perf_counter()
            hasard.bit_generator.state = copy.deepcopy(etat_numpy)
            print(categorie, '/', methode, ': apprentissage et calibration', flush=True)
            if methode != 'ia':
                modele = a.apprendre_classique(apprentissage, hasard, GRAINE,
                                               spatial=categorie == 'metal_nut' and methode == 'classique',
                                               periodique=categorie == 'grid' and methode == 'classique')
                modeles[categorie][methode] = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in modele.items()}
                def calculer(chemin):
                    return a.carte_classique(a.lire_image(chemin, 448 if 'periode' in modele else 224), modele)
            else:
                if appareil == 'cuda':
                    torch.cuda.set_rng_state(etat_cuda)
                ia, sauvegarde = a.apprendre_ia(apprentissage, reseau, appareil, hasard, etat_torch)
                modeles[categorie]['ia'] = sauvegarde
                def calculer(chemin):
                    return a.carte_ia(a.lire_image(chemin, 448), reseau, appareil, ia)
            seuils, pixel = a.calibrer([calculer(p) for p in calibration])
            modeles[categorie][methode + '_seuils'] = seuils
            modeles[categorie][methode + '_pixel'] = pixel
            lignes, cartes, masques = [], [], []
            for chemin in test:
                instant = time.perf_counter()
                carte, zone = calculer(chemin)
                secondes_image = time.perf_counter()-instant
                assert np.isfinite(carte).all()
                petite, masque = a.redimensionner(carte, 224), a.lire_masque(chemin)
                iou = a.intersection_union(petite > pixel, masque)
                cartes.append(petite)
                masques.append(masque)
                for agregation, score in a.scores_image(carte, zone).items():
                    lignes.append(dict(categorie=categorie, methode=methode, agregation=agregation,
                        image=chemin.relative_to(args.data).as_posix(), defaut=int(chemin.parent.name != 'good'),
                        score=score, seuil_image=seuils[agregation], decision=int(score > seuils[agregation]),
                        seuil_pixel=pixel, iou=iou, secondes_image=secondes_image))
                if chemin in cas and methode != 'temoin_global':
                    cas[chemin][3][methode], cas[chemin][4][methode] = petite, pixel
                    cas[chemin][5][methode] = a.scores_image(carte, zone)['maximum'] > seuils['maximum']
            auroc_pixel = a.roc_auc_score(np.stack(masques).ravel(), np.stack(cartes).ravel())
            duree = time.perf_counter()-debut
            for agregation in seuils:
                mesures.append(dict(categorie=categorie, methode=methode, agregation=agregation,
                    **a.resumer([r for r in lignes if r['agregation'] == agregation]),
                    auroc_pixel=auroc_pixel, secondes=duree))
            predictions.extend(lignes)
            print(f'  terminé en {duree:.1f} s', flush=True)
        illustrations[categorie] = [cas[args.data / p] for p in choisir_cas(categorie, predictions)]
    for nom, lignes in [('predictions', predictions), ('mesures', mesures), ('partitions', partitions)]:
        ecrire_csv(sortie / (nom + '.csv'), lignes)
    ecrire_csv(sortie / 'apprentissage.csv', [dict(categorie=c, **p) for c, m in modeles.items() for p in m['ia']['courbe']])
    torch.save(modeles, sortie / 'modeles.pt')
    with PdfPages(sortie / 'figures.pdf') as pdf:
        dessiner_bilan(pdf, predictions, modeles)
        for categorie, exemples in illustrations.items():
            dessiner_cas(pdf, categorie, exemples)
    contexte = [f'Graine : {GRAINE}', f'Appareil : {appareil}', f'Python : {platform.python_version()}',
        f'torch : {torch.__version__}', f'numpy : {np.__version__}',
        f'Duree totale secondes : {time.perf_counter()-DEBUT:.3f}',
        'Aucun cache de descripteurs/resultats ; poids ImageNet reutilisables ; imports et figures inclus.',
        'Installation et telechargements exclus. CPU : quatre threads. Six controles numeriques passes.',
        'Classique : grilles reconstruction periodique448 ; ecrous Gabor224 alignes et covariance par position.',
        'Grilles : periode saine, autocorrelation par image, mediane de six repetitions et residu normalise MAD.',
        'Temoin global Gabor18D/8groupes conserve pour les deux categories ; aucune annotation dans les cartes.',
        'IA : WideResNet50-2 fige, 448px, 1536D ; 128 regions/image ; 160x16 mises a jour de 1024 exemples.',
        'Perturbations saines synthetiques sigma=.015 ; marge=.5 ; Adam 1e-4/2e-4, penalisation 1e-5.',
        'Quantiles sains image=.95, pixel=.995, higher ; comparaison stricte > ; IoU et AUROC pixel a224.',
        'Scores/calibration natifs : IA448, grilles periodiques448 ; Gabor224 et ROI pour ecrous alignes.',
        'Etude exploratoire : test deja consulte ; choix des methodes informes par les essais archives.']
    for nom in ('anomalies.py', 'run.py'):
        contexte.append(nom + ' SHA256 : ' + hashlib.sha256((RACINE / nom).read_bytes()).hexdigest())
    (sortie / 'execution.txt').write_text('\n'.join(contexte)+'\n', encoding='utf-8')
    print('Résultats sauvegardés dans', sortie, flush=True)


if __name__ == '__main__':
    main()
