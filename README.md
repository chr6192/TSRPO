## 外部依赖
- `verl`: 
  - 来源: git@github.com:volcengine/verl.git
  - 版本: main

## 由subtree方式引入第三方RL训练框架verl

### 添加verl-origin
git remote add verl-origin git@github.com:volcengine/verl.git

### 设置main分支为subtree
git subtree add --prefix=verl verl-origin main --squash

### 查看远程所有 tag
git ls-remote --tags verl-origin

### 显式 fetch tags
git fetch verl-origin --tags

### 更新subtree
git subtree pull --prefix=verl verl-origin xxx --squash
git commit -m "chore: update verl to version-xxx"

