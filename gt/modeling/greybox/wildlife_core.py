"""Wildlife grey-box v2. Per region: food F, prey X, predators Y; corridor transit pools.
Prey: food-limited births, background death, predation (type II, reduced by shelter), harvest (limited by stock).
Predators: strongly self-limited (crowding Y^2) with a small immigration/alternative-food floor and weak prey
coupling -> they relax quickly from the reset level to ~2 whatever prey do (as observed).
Controls: hunting_quota, habitat_protection, corridor_access."""

PARAMS = {
    'Fmax_n': (50.0, 2000.0, 400.0), 'Fmax_s': (50.0, 2000.0, 400.0),
    'renew': (0.001, 0.5, 0.05), 'hab_n': (0.0, 3.0, 1.0), 'hab_s': (0.0, 3.0, 0.3),
    'eat': (0.0, 1.0, 0.1), 'K': (1.0, 1000.0, 100.0), 'birth': (0.0, 1.0, 0.2), 'pdeath': (0.0, 0.3, 0.05),
    'attack': (0.0, 0.1, 0.01), 'shelter': (0.0, 0.95, 0.3),
    'conv': (0.0, 0.2, 0.01), 'ydeath': (0.0, 0.3, 0.05), 'crowd_y': (0.0, 0.1, 0.01), 'imm': (0.0, 1.0, 0.1),
    'hunt_n': (0.0, 1.0, 0.5), 'hunt_eff': (0.0, 3.0, 1.0), 'hunt_k': (0.1, 100.0, 10.0),
    'mig_x': (0.0, 0.2, 0.02), 'mig_y': (0.0, 0.2, 0.0), 'travel': (0.02, 1.0, 0.2), 'f0': (0.05, 1.0, 0.5),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0
    return [P['f0'] * P['Fmax_n'] + z, P['f0'] * P['Fmax_s'] + z, y0[0], y0[1], y0[2], y0[3], z, z, z, z]


def _region(F, X, Y, Fmax, hab, hunt, P, xp):
    renew = P['renew'] * (1.0 + hab) * (Fmax - F)
    feed = X * F / (F + P['K'])
    eaten = xp.minimum(P['eat'] * feed, F + renew)
    births = P['birth'] * feed
    pred = P['attack'] * (1.0 - P['shelter'] * hab) * X * Y
    harvest = P['hunt_eff'] * hunt * X / (X + P['hunt_k'])
    F = xp.relu(F + renew - eaten)
    Xn = xp.relu(X + births - P['pdeath'] * X - pred - harvest)
    Yn = xp.relu(Y + P['conv'] * pred - P['ydeath'] * Y - P['crowd_y'] * Y * Y + P['imm'])
    return F, Xn, Yn


def step(x, u, P, xp):
    Fn, Fs, Xn, Yn, Xs, Ys, TXns, TYns, TXsn, TYsn = x
    hunt, hab, corr = u[0], u[1], u[2]
    Fn, Xn2, Yn2 = _region(Fn, Xn, Yn, P['Fmax_n'], P['hab_n'] * hab, hunt * P['hunt_n'], P, xp)
    Fs, Xs2, Ys2 = _region(Fs, Xs, Ys, P['Fmax_s'], P['hab_s'] * hab, hunt * (1.0 - P['hunt_n']), P, xp)
    dxn, dyn = corr * P['mig_x'] * Xn2, corr * P['mig_y'] * Yn2
    dxs, dys = corr * P['mig_x'] * Xs2, corr * P['mig_y'] * Ys2
    axns, ayns = P['travel'] * TXns, P['travel'] * TYns
    axsn, aysn = P['travel'] * TXsn, P['travel'] * TYsn
    Xn = Xn2 - dxn + axsn; Yn = Yn2 - dyn + aysn
    Xs = Xs2 - dxs + axns; Ys = Ys2 - dys + ayns
    TXns = TXns + dxn - axns; TYns = TYns + dyn - ayns
    TXsn = TXsn + dxs - axsn; TYsn = TYsn + dys - aysn
    return [Fn, Fs, Xn, Yn, Xs, Ys, TXns, TYns, TXsn, TYsn], [Xn, Yn, Xs, Ys]
