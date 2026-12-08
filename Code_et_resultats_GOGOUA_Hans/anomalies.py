"""Reconstruction périodique, statistiques de Gabor et IA inspirée de SimpleNet."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi, signal, linalg
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

def lire_image(chemin, taille=224):
    with Image.open(chemin) as image:
        return np.asarray(image.convert('RGB').resize((taille, taille),
                          Image.Resampling.BILINEAR), dtype=np.float32) / 255

def lire_masque(chemin):
    if chemin.parent.name == 'good':
        return np.zeros((224, 224), bool)
    fichier = chemin.parents[2] / 'ground_truth' / chemin.parent.name / (chemin.stem + '_mask.png')
    with Image.open(fichier) as image:
        return np.asarray(image.convert('L').resize((224, 224), Image.Resampling.NEAREST)) > 0

def separer(dossier, hasard):
    saines = sorted((dossier / 'train/good').glob('*.png'))
    test = sorted((dossier / 'test').glob('*/*.png'))
    if len(saines) < 10 or not test:
        raise ValueError(f'Données absentes : {dossier}')
    ordre = hasard.permutation(len(saines))
    nombre = int(np.ceil(.2 * len(saines)))
    # Trier stabilise l'ordre des exemples et le choix du gabarit sain.
    return sorted(saines[i] for i in ordre[nombre:]), sorted(saines[i] for i in ordre[:nombre]), test

def redimensionner(carte, taille):
    return F.interpolate(torch.from_numpy(carte.astype(np.float32))[None, None],
                         (taille, taille), mode='bilinear', align_corners=False)[0, 0].numpy()

def gabor(image):
    lisse = ndi.gaussian_filter(image, (1, 1, 0))
    moyenne = ndi.uniform_filter(lisse, (15, 15, 1))
    ecart = np.sqrt(np.maximum(ndi.uniform_filter(lisse ** 2, (15, 15, 1)) - moyenne ** 2, 0))
    gris = image @ np.array([.299, .587, .114], np.float32)
    energies = []
    for frequence in (.0625, .125, .25):
        sigma = .56 / frequence
        rayon = int(np.ceil(3 * sigma))
        y, x = np.mgrid[-rayon:rayon + 1, -rayon:rayon + 1]
        for angle in np.arange(4) * np.pi / 4:
            direction = x * np.cos(angle) + y * np.sin(angle)
            noyau = np.exp(-(x*x + y*y) / (2*sigma*sigma)) * np.exp(2j*np.pi*frequence*direction)
            noyau -= noyau.mean()  # Ignorer une intensité uniforme, privilégier la texture.
            noyau /= np.sqrt(np.sum(np.abs(noyau) ** 2))
            reponse = signal.fftconvolve(np.pad(gris, rayon, mode='reflect'), noyau, mode='valid')
            energies.append(np.sqrt(np.maximum(ndi.uniform_filter(np.abs(reponse) ** 2, 15), 0)))
    return np.concatenate([moyenne, ecart, np.stack(energies, -1)], -1)[2::4, 2::4].reshape(-1, 18).astype(np.float32)

def silhouette(image):
    gris = image @ np.array([.299, .587, .114], np.float32)
    hist, _ = np.histogram(gris, bins=256, range=(0, 1))
    probabilites = hist / hist.sum()
    poids = probabilites.cumsum()
    moyenne = (probabilites * np.arange(256)).cumsum()
    variance = np.full(256, -np.inf)
    valide = poids * (1 - poids) > 1e-12
    variance[valide] = (moyenne[-1]*poids[valide] - moyenne[valide])**2 / (poids[valide]*(1-poids[valide]))
    seuil = (variance.argmax()+1)/256 if valide.any() else gris.mean()
    groupes, nombre = ndi.label(ndi.binary_closing(gris > seuil, iterations=2))
    if not nombre:
        raise ValueError('Silhouette introuvable : image trop différente des écrous attendus.')
    effectifs = np.bincount(groupes.ravel())
    effectifs[0] = 0
    forme = ndi.binary_fill_holes(groupes == effectifs.argmax())
    return forme, ndi.binary_dilation(forme, iterations=4)

def transformer(tableau, angle, centre, inverse=False, ordre=1):
    angle = np.deg2rad(angle)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    milieu = (np.array(tableau.shape[:2])-1)/2
    matrice, decalage = (rotation.T, milieu-rotation.T@centre) if inverse else (rotation, centre-rotation@milieu)
    def appliquer(plan):
        return ndi.affine_transform(plan, matrice, offset=decalage, order=ordre, mode='constant', cval=0, prefilter=False)
    return np.stack([appliquer(tableau[..., k]) for k in range(3)], -1) if tableau.ndim == 3 else appliquer(tableau)

def decrire_classique(image, gabarit=None):
    zone = np.ones((224, 224), bool)
    angle, centre = 0., np.array([111.5, 111.5])
    if gabarit is not None:
        forme, zone = silhouette(image)
        centre = np.array(ndi.center_of_mass(forme))
        petite = redimensionner(forme.astype(float), 64)
        centre_petit = (centre+.5)*64/224-.5
        meilleur = -1.
        for candidat in range(0, 360, 5):
            essai = transformer(petite, candidat, centre_petit) > .5
            accord = 2*np.sum(essai & gabarit) / max(essai.sum()+gabarit.sum(), 1)
            if accord > meilleur:
                angle, meilleur = candidat, accord
        image = transformer(image, angle, centre)
        zone = transformer(zone.astype(float), angle, centre, ordre=0) > .5
    return gabor(image), zone, angle, centre

def apprendre_classique(chemins, hasard, graine, spatial=False, periodique=False):
    if periodique:
        return dict(periode=apprendre_periode(chemins))
    gabarit = None
    if spatial:
        forme, _ = silhouette(lire_image(chemins[0]))
        gabarit = redimensionner(transformer(forme.astype(float), 0, np.array(ndi.center_of_mass(forme))), 64) > .5
    champs, zones, exemples = [], [], []
    for chemin in chemins:
        valeurs, zone, _, _ = decrire_classique(lire_image(chemin), gabarit)
        valides = zone[2::4, 2::4].ravel()
        exemples.append(valeurs[hasard.choice(np.flatnonzero(valides), 128, replace=False)])
        champs.append(valeurs)
        zones.append(valides)
    exemples = np.concatenate(exemples)
    centre, echelle = exemples.mean(0), np.maximum(exemples.std(0), 1e-4)
    z = (exemples-centre)/echelle
    groupes = MiniBatchKMeans(8, random_state=graine, n_init=3, batch_size=1024).fit_predict(z)
    moyennes, blanchiments = [], []
    for groupe in range(8):
        estimation = LedoitWolf().fit(z[groupes == groupe])
        valeurs, vecteurs = linalg.eigh(estimation.covariance_)
        moyennes.append(estimation.location_)
        blanchiments.append(vecteurs @ np.diag(1/np.sqrt(np.maximum(valeurs, 1e-8))))
    modele = dict(centre=centre, echelle=echelle, moyennes=np.array(moyennes, np.float32),
                  blanchiments=np.array(blanchiments, np.float32), gabarit=gabarit)
    if spatial:
        z = (np.stack(champs)-centre)/echelle
        zones = np.stack(zones)
        support = zones.sum(0) >= 20
        moyenne = np.zeros((3136, 18), np.float32)
        precision = np.zeros((3136, 18, 18), np.float32)
        for position in np.flatnonzero(support):
            estimation = LedoitWolf().fit(z[zones[:, position], position])
            moyenne[position], precision[position] = estimation.location_, estimation.precision_
        modele.update(support=support, moyenne=moyenne, precision=precision)
    return modele

def carte_classique(image, modele):
    if "periode" in modele:
        carte, _, _ = reconstruire_periodique(image, modele["periode"])
        return carte, np.ones(carte.shape, bool)
    valeurs, zone, angle, centre = decrire_classique(image, modele['gabarit'])
    z = (valeurs-modele['centre'])/modele['echelle']
    distances = [np.sum(((z-m)@w)**2, axis=1) for m, w in zip(modele['moyennes'], modele['blanchiments'])]
    distance = np.sqrt(np.maximum(np.min(distances, axis=0), 0))
    if modele['gabarit'] is not None:
        support = modele['support']
        delta = z[support]-modele['moyenne'][support]
        distance[support] = np.sqrt(np.maximum(np.einsum('ni,nij,nj->n', delta, modele['precision'][support], delta), 0))
    carte = ndi.gaussian_filter(redimensionner(distance.reshape(56, 56), 224), 2)
    if modele['gabarit'] is not None:
        carte = transformer(np.where(zone, carte, 0), angle, centre, inverse=True)
        zone = transformer(zone.astype(float), angle, centre, inverse=True, ordre=0) > .5
        carte = np.where(zone, carte, 0)
    return carte, zone

def apprendre_periode(chemins):
    puissance = np.zeros((224, 224))
    fenetre = np.outer(np.hanning(224), np.hanning(224))
    for chemin in chemins:
        gris = lire_image(chemin).mean(2)
        spectre = np.abs(np.fft.fftshift(np.fft.fft2((gris-gris.mean())*fenetre)))**2
        puissance += spectre / max(spectre.sum(), 1e-10)
    y, x = np.mgrid[-112:112, -112:112]
    rayon = np.hypot(y, x)
    valide = (rayon >= 6) & (rayon <= 56) & (y > 0)
    i, j = np.unravel_index(np.where(valide, puissance, -1).argmax(), puissance.shape)
    # Trois directions à environ 60 degrés relient les motifs de cette grille.
    return float(448 / (np.hypot(i-112, j-112)*np.sqrt(3)/2))

def reconstruire_periodique(image,periode):
    gris=image@np.array([.299,.587,.114],np.float32)
    taille=len(gris);milieu=taille//2
    # La fenêtre évite de confondre les bords de l'image avec la périodicité.
    lisse=ndi.gaussian_filter(gris,.6)
    motif=(lisse-ndi.gaussian_filter(lisse,periode/2))*np.outer(np.hanning(taille),np.hanning(taille))
    autocorrelation=np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(motif))**2).real)
    y,x=np.mgrid[-milieu:taille-milieu,-milieu:taille-milieu]
    rayon=np.hypot(y,x)
    candidats=np.argwhere((autocorrelation==ndi.maximum_filter(autocorrelation,7))&
        (rayon>.8*periode)&(rayon<1.2*periode)&((y>0)|((y==0)&(x>0))))
    directions=[]
    for i,j in sorted(candidats,key=lambda p:autocorrelation[tuple(p)],reverse=True):
        vecteur=np.array([i-milieu,j-milieu],float)
        if any(abs(vecteur@v)/(np.linalg.norm(vecteur)*np.linalg.norm(v))>.87 for v in directions):
            continue
        for axe in [0,1]:
            avant=[i,j];apres=[i,j];avant[axe]-=1;apres[axe]+=1
            gauche,droite=autocorrelation[tuple(avant)],autocorrelation[tuple(apres)]
            denominateur=gauche-2*autocorrelation[i,j]+droite
            vecteur[axe]+=np.clip(.5*(gauche-droite)/denominateur,-.5,.5) if denominateur else 0
        directions.append(vecteur)
        if len(directions)==3:break
    if len(directions)<2:
        raise ValueError('Motif périodique insuffisamment identifiable.')
    voisins=[ndi.shift(lisse,signe*v,order=1,mode='constant',cval=np.nan,prefilter=False)
             for v in directions for signe in [-1,1]]
    reference=np.nanmedian(np.stack(voisins),axis=0)
    residu=ndi.gaussian_filter(np.abs(lisse-reference),1)
    # L'échelle robuste distingue un écart local du bruit de reconstruction courant.
    mediane=np.median(residu)
    echelle=max(1.4826*np.median(np.abs(residu-mediane)),.005)
    carte=np.maximum((residu-mediane)/echelle,0).astype(np.float32)
    return carte,reference,np.array(directions)

def charger_reseau(appareil, cache):
    from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
    torch.hub.set_dir(str(cache))
    reseau = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()
    reseau.layer4, reseau.fc = nn.Identity(), nn.Identity()  # Ces couches ne contribuent pas aux descriptions.
    return reseau.requires_grad_(False).to(appareil)

@torch.inference_mode()
def decrire_ia(image, reseau, appareil):
    x = torch.from_numpy(image.transpose(2, 0, 1).copy())[None].to(appareil)
    x = (x-x.new_tensor([.485, .456, .406])[None, :, None, None])/x.new_tensor([.229, .224, .225])[None, :, None, None]
    x = reseau.maxpool(reseau.relu(reseau.bn1(reseau.conv1(x))))
    x = reseau.layer1(x)
    a = reseau.layer2(x)
    b = reseau.layer3(a)
    a, b = F.avg_pool2d(a, 3, 1, 1), F.avg_pool2d(b, 3, 1, 1)
    b = F.interpolate(b, a.shape[-2:], mode='bilinear', align_corners=False)
    # La conversion reproduit la précision de stockage de l'expérience de référence.
    return torch.cat([a, b], 1)[0].permute(1, 2, 0).reshape(-1, 1536).cpu().numpy().astype(np.float16).astype(np.float32)

def construire_ia(appareil):
    adaptateur = nn.Linear(1536, 1536, bias=False)
    nn.init.eye_(adaptateur.weight)
    discriminateur = nn.Sequential(nn.Linear(1536, 512), nn.BatchNorm1d(512), nn.LeakyReLU(.2), nn.Linear(512, 1))
    return nn.Sequential(adaptateur, discriminateur).to(appareil)

def apprendre_ia(chemins, reseau, appareil, hasard, etat_torch):
    exemples = []
    for chemin in chemins:
        valeurs = decrire_ia(lire_image(chemin, 448), reseau, appareil)
        exemples.append(valeurs[hasard.choice(len(valeurs), 128, replace=False)])
    pool = torch.from_numpy(np.concatenate(exemples)).to(appareil)
    # Même initialisation pour les catégories ; aucun choix d'époque sur le test.
    torch.set_rng_state(etat_torch)
    modele = construire_ia(appareil)
    optimiseur = torch.optim.Adam([{'params': modele[0].parameters(), 'lr': .0001},
                                   {'params': modele[1].parameters(), 'lr': .0002}], weight_decay=1e-5)
    initial = modele[0].weight.detach().clone()
    courbe = []
    for epoque in range(160):
        modele.train()
        pertes = []
        for _ in range(16):
            indices = torch.randint(len(pool), (1024,), device=appareil)
            sain = modele[0](pool[indices])
            artificiel = sain + .015*torch.randn_like(sain)
            score_sain, score_artificiel = modele[1](torch.cat([sain, artificiel])).flatten().chunk(2)
            perte = F.relu(.5-score_sain).mean() + F.relu(.5+score_artificiel).mean()
            assert torch.isfinite(perte)
            optimiseur.zero_grad(set_to_none=True)
            perte.backward()
            optimiseur.step()
            pertes.append(perte.item())
        courbe.append(dict(epoque=epoque+1, perte=float(np.mean(pertes))))
    modele.eval()
    variation = float((modele[0].weight-initial).abs().max().item())
    assert variation > 0
    return modele, dict(poids={k: v.detach().cpu() for k, v in modele.state_dict().items()},
                        courbe=courbe, variation=variation, exemples=len(pool))

@torch.inference_mode()
def carte_ia(image, reseau, appareil, modele):
    valeurs = torch.from_numpy(decrire_ia(image, reseau, appareil)).to(appareil)
    # Le discriminateur attribue un score positif au sain : inverser son signe donne l'anomalie.
    scores = torch.cat([-modele(lot).flatten() for lot in valeurs.split(1024)]).cpu().numpy()
    return ndi.gaussian_filter(redimensionner(scores.reshape(56, 56), 448), 8), np.ones((448, 448), bool)

def scores_image(carte, zone):
    valeurs = carte[zone]
    nombre = max(1, int(np.ceil(.01*len(valeurs))))
    return {'maximum': float(valeurs.max()), 'top1': float(np.partition(valeurs, -nombre)[-nombre:].mean())}

def calibrer(cartes):
    scores = [scores_image(c, z) for c, z in cartes]
    seuils = {nom: float(np.quantile([s[nom] for s in scores], .95, method='higher')) for nom in scores[0]}
    pixel = float(np.quantile(np.concatenate([c[z] for c, z in cartes]), .995, method='higher'))
    return seuils, pixel

def intersection_union(prediction, verite):
    union = np.count_nonzero(prediction | verite)
    return np.count_nonzero(prediction & verite)/union if union else 1.

def resumer(lignes):
    vrais = np.array([r['defaut'] for r in lignes], bool)
    decisions = np.array([r['decision'] for r in lignes], bool)
    tp, fp = int(np.sum(vrais & decisions)), int(np.sum(~vrais & decisions))
    fn, tn = int(np.sum(vrais & ~decisions)), int(np.sum(~vrais & ~decisions))
    ious = np.array([r['iou'] for r in lignes])
    return dict(auroc=roc_auc_score(vrais, [r['score'] for r in lignes]), tp=tp, fp=fp, fn=fn, tn=tn,
                rappel=tp/(tp+fn), precision=tp/(tp+fp) if tp+fp else 0., f1=2*tp/(2*tp+fp+fn),
                iou_moyenne=float(ious[vrais].mean()), iou_mediane=float(np.median(ious[vrais])),
                tp_mal_localises=int(np.sum(vrais & decisions & (ious < .10))))
