import hashlib, secrets, smtplib
from email.message import EmailMessage
from datetime import datetime, timedelta
from .config import settings
from .models import EmailActionToken, EmailVerificationStatus, User

def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()

def issue_token(db, user, purpose):
    raw = secrets.token_urlsafe(36)
    row = EmailActionToken(user_id=user.id, purpose=purpose, token_hash=token_hash(raw),
                           expires_at=datetime.utcnow()+timedelta(minutes=settings.email_token_minutes))
    db.add(row); db.commit()
    return raw

def send_email(to, subject, body):
    if not settings.smtp_host or not settings.smtp_from:
        return False
    msg=EmailMessage(); msg['Subject']=subject; msg['From']=settings.smtp_from; msg['To']=to; msg.set_content(body)
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as server:
        if settings.smtp_use_tls: server.starttls()
        if settings.smtp_username: server.login(settings.smtp_username, settings.smtp_password)
        server.send_message(msg)
    return True

def send_action_email(db, user, purpose):
    token=issue_token(db,user,purpose)
    base=settings.public_backend_url.rstrip('/')
    if purpose=='verify':
        link=f'{base}/api/auth/verify-email?token={token}'
        subject='Verify your ClarifAI email'
        body=f'Hello {user.name},\n\nVerify your email by opening this link (valid for {settings.email_token_minutes} minutes):\n{link}\n'
    else:
        front=settings.frontend_origin.rstrip("/")
        link=f'{front}/reset-password?token={token}'
        subject='Reset your ClarifAI password'
        body=f'Hello {user.name},\n\nUse this link to reset your password (valid for {settings.email_token_minutes} minutes):\n{link}\n'
    try:
        return send_email(user.email,subject,body), link
    except Exception:
        return False, None

def consume_token(db, raw, purpose):
    row=db.query(EmailActionToken).filter_by(token_hash=token_hash(raw),purpose=purpose,used=False).first()
    if not row or row.expires_at < datetime.utcnow(): return None
    row.used=True; db.commit()
    return db.get(User,row.user_id)

def set_verified(db,user):
    status=db.query(EmailVerificationStatus).filter_by(user_id=user.id).first()
    if not status:
        status=EmailVerificationStatus(user_id=user.id,verified=True); db.add(status)
    else: status.verified=True
    db.commit()

def is_verified(db,user):
    status=db.query(EmailVerificationStatus).filter_by(user_id=user.id).first()
    return bool(status and status.verified)
