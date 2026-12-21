# Explain the (x+w)*b plateau exactly: GD with step eta converges to the optimum (w,b)=(c/m, m) only if
# eta * lambda_max(Hessian at optimum) < 2. Hessian at zero residual = (2/N) sum_i J_i^T J_i, J_i = [b, x_i + w].
import torch
torch.manual_seed(0)
K,N,LR,T=4096,16,0.05,5000
xs=torch.linspace(-2,2,N)
x=xs.reshape(1,N,1).expand(K,N,1)
m=torch.empty(K,1,1).uniform_(-3,3); c=torch.empty(K,1,1).uniform_(-3,3); y=m*x+c
w=torch.zeros(K,1,1,requires_grad=True); b=torch.zeros(K,1,1,requires_grad=True)
opt=torch.optim.SGD([w,b],LR)
for t in range(T):
    loss=(((x+w)*b-y)**2).mean(dim=(1,2)); opt.zero_grad(); loss.sum().backward(); opt.step()
loss=loss.detach().flatten()
ws,bs=(c/m).flatten(),m.flatten()
J=torch.stack([bs[:,None].expand(K,N), xs[None]+ws[:,None]],-1)  # K,N,2
H=2/N*J.transpose(1,2)@J
lam=torch.linalg.eigvalsh(H)[:,-1]
stable=LR*lam<2
print(f"tasks predicted unstable (eta*lam_max>=2): {(~stable).float().mean():.3f}")
print(f"mean final loss | predicted stable  : {loss[stable].mean():.2e}  (frac fit<1e-6: {(loss[stable]<1e-6).float().mean():.3f})")
print(f"mean final loss | predicted unstable: {loss[~stable].mean():.2e}  (frac fit<1e-6: {(loss[~stable]<1e-6).float().mean():.3f})")
print(f"overall mean loss {loss.mean():.2e}; share of total loss from predicted-unstable tasks: {loss[~stable].sum()/loss.sum():.3f}")
