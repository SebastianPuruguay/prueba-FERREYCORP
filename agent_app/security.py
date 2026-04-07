from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, Header, HTTPException, status

from agent_app.config import settings
from agent_app.schemas import AuthTokenPayload


def create_token(sub: str, role: str) -> str:
    expire_at = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {"sub": sub, "role": role, "exp": expire_at}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def issue_demo_token(access_code: str, user_name: str) -> tuple[str, str]:
    if not settings.demo_access_enabled or not settings.demo_access_code:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="El acceso demo por clave no esta habilitado.",
        )

    if access_code != settings.demo_access_code:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clave demo invalida.",
        )

    safe_user = user_name.strip().replace(" ", "-").lower() or "demo-user"
    role = settings.demo_access_role
    return create_token(sub=safe_user, role=role), safe_user


def decode_token(token: str) -> AuthTokenPayload:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        return AuthTokenPayload.model_validate(payload)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalido o expirado.",
        ) from exc


def get_current_user(authorization: str | None = Header(default=None)) -> AuthTokenPayload:
    if settings.auth_mode.lower() == "disabled":
        return AuthTokenPayload(sub="local-demo", role="admin")

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Se requiere header Authorization Bearer.",
        )

    token = authorization.split(" ", 1)[1].strip()
    return decode_token(token)


def require_admin(current_user: AuthTokenPayload = Depends(get_current_user)) -> AuthTokenPayload:
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Se requiere rol admin para esta operacion.",
        )
    return current_user
