"""Wildlife grey-box: two regions (north, south), each with food F, prey X, predators Y; corridor transit pools.
Food renews toward capacity (habitat boosts renewal, more in the north), prey births need food, predation
(type II) reduced by shelter from habitat, harvest requests split between regions, corridor sends migrants
that arrive after a travel delay. Controls: hunting_quota, habitat_protection, corridor_access."""

PARAMS = {
    'Fmax_n': (50.0, 1000.0, 300.0), 'Fmax_s': (50.0, 1000.0, 300.0),
    'renew': (0.001, 0.5, 0.05), 'hab_n': (0.0, 3.0, 1.0), 'hab_s': (0.0, 3.0, 0.3),
    'eat': (0.0, 0.5, 0.05), 'K': (1.0, 500.0, 50.0), 'birth': (0.0, 0.5, 0.1), 'pdeath': (0.0, 0.2, 0.02),
    'attack': (0.0, 0.2, 0.02), 'handle': (0.0, 1.0, 0.05), 'shelter': (0.0, 0.95, 0.3),
    'conv': (0.0, 1.0, 0.1), 'ydeath': (0.0, 0.2, 0.03), 'hunt_n': (0.0, 1.0, 0.5), 'hunt_eff': (0.0, 2.0, 0.5),
    'mig_x': (0.0, 0.2, 0.02), 'mig_y': (0.0, 0.2, 0.02), 'travel': (0.02, 1.0, 0.1),
    'f0': (0.1, 1.0, 0.6), 'crowd': (0.0, 0.05, 0.0),
}


def init_state(y0, P, xp):
    z = y0[0] * 0.0
    return [P['f0'] * P['Fmax_n'] + z, P['f0'] * P['Fmax_s'] + z, y0[0], y0[1], y0[2], y0[3], z, z, z, z]


def _region(F, X, Y, Fmax, hab, harvest_req, P, xp):
    renew = P['renew'] * (1.0 + hab) * (Fmax - F)
    feed = X * F / (F + P['K'])
    eaten = xp.minimum(P['eat'] * feed, F + renew)
    births = P['birth'] * feed - P['crowd'] * X * X
    risk = 1.0 - P['shelter'] * hab
    pred = P['attack'] * risk * X * Y / (1.0 + P['attack'] * P['handle'] * X)
    harvest = xp.minimum(harvest_req * P['hunt_eff'], 0.5 * X)
    F = F + renew - eaten
    Xn = X + births - P['pdeath'] * X - pred - harvest
    Yn = Y + P['conv'] * pred - P['ydeath'] * Y
    return F, Xn, Yn


def step(x, u, P, xp):
    Fn, Fs, Xn, Yn, Xs, Ys, TXns, TYns, TXsn, TYsn = x
    hunt, hab, corr = u[0], u[1], u[2]
    Fn, Xn2, Yn2 = _region(Fn, Xn, Yn, P['Fmax_n'], P['hab_n'] * hab, hunt * P['hunt_n'], P, xp)
    Fs, Xs2, Ys2 = _region(Fs, Xs, Ys, P['Fmax_s'], P['hab_s'] * hab, hunt * (1.0 - P['hunt_n']), P, xp)
    # departures (new journeys need the corridor), arrivals from transit continue regardless
    dxn, dyn = corr * P['mig_x'] * Xn2, corr * P['mig_y'] * Yn2
    dxs, dys = corr * P['mig_x'] * Xs2, corr * P['mig_y'] * Ys2
    axns, ayns = P['travel'] * TXns, P['travel'] * TYns
    axsn, aysn = P['travel'] * TXsn, P['travel'] * TYsn
    Xn = xp.relu(Xn2 - dxn + axsn); Yn = xp.relu(Yn2 - dyn + aysn)
    Xs = xp.relu(Xs2 - dxs + axns); Ys = xp.relu(Ys2 - dys + ayns)
    TXns = TXns + dxn - axns; TYns = TYns + dyn - ayns
    TXsn = TXsn + dxs - axsn; TYsn = TYsn + dys - aysn
    return [Fn, Fs, Xn, Yn, Xs, Ys, TXns, TYns, TXsn, TYsn], [Xn, Yn, Xs, Ys]
