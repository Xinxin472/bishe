import sys
import os
import json
import bcrypt
import uvicorn
from datetime import date, datetime, timedelta
from typing import Generator, Annotated, Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, status, APIRouter
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlmodel import Session, SQLModel, Field, Relationship, select
from jose import JWTError, jwt

# ==========================================
# 0. 导入 AI 模型服务
# ==========================================
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'main'))

try:
    from model.service import answer
except ImportError:
    print("[警告] 未找到 model.service，AI 对话功能可能无法使用")

    def answer(msg, hist, mode):
        yield "AI 模型未连接，这是模拟回复。"

# ==========================================
# 1. 数据库与 JWT 配置
# ==========================================
DATABASE_URL = "sqlite:///db01.db"
SECRET_KEY = "your-secret-key"  
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24

engine = create_engine(DATABASE_URL, echo=False) 

def get_session() -> Generator:
    with Session(engine) as session:
        yield session

SessionDep = Annotated[Session, Depends(get_session)]

# ==========================================
# 2. 密码与 Token 工具函数
# ==========================================
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/login/")

def hash_password(password: str) -> str:
    pwd_bytes = password.encode('utf-8')
    salt = bcrypt.gensalt()
    hashed_pwd = bcrypt.hashpw(pwd_bytes, salt)
    return hashed_pwd.decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2_scheme), session: Session = Depends(get_session)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="认证失败，请重新登录",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub") 
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    
    user = session.exec(select(User).where(User.username == username)).first()
    if user is None:
        raise credentials_exception
    return user

# ==========================================
# 3. 数据库模型 (Models)
# ==========================================
class BaseModels(SQLModel):
    create_date: Optional[date] = None
    update_date: Optional[date] = None

class UserBase(BaseModels):
    username: str = Field(unique=True, index=True)
    email: str
    phone: str

class User(UserBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    password: str
    sessions: List["ChatSession"] = Relationship(back_populates="user")

class UserPublic(UserBase):
    id: int

class UserResponse(BaseModel):
    message: str
    data: Optional[UserPublic] = None

class ChatSession(BaseModels, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    title: str = Field(default="新对话")
    user_id: int = Field(foreign_key="user.id")
    user: User = Relationship(back_populates="sessions")
    messages: List["ChatMessage"] = Relationship(back_populates="session", cascade_delete=True)

class ChatMessage(BaseModels, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    role: str
    content: str
    session_id: int = Field(foreign_key="chatsession.id")
    session: ChatSession = Relationship(back_populates="messages")

class SessionCreate(BaseModel):
    title: str = "新对话"


class SessionRename(BaseModel):
    title: str

class ChatRequest(BaseModel):
    session_id: int
    userMessage: str
    history: list = []
    mode: str = "normal"

# ==========================================
# 4. 路由定义 (Routers)
# ==========================================
login_router = APIRouter()
user_router = APIRouter()
chat_router = APIRouter()


@login_router.post("/", summary="登录获取Token")
async def login(session: SessionDep, form_data: OAuth2PasswordRequestForm = Depends()):
    statement = select(User).where(User.username == form_data.username)
    user = session.exec(statement).first()
    if not user or not verify_password(form_data.password, user.password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}

@user_router.post("/", response_model=UserResponse, summary="添加用户")
async def create_user(user_data: User, session: SessionDep):
    if session.exec(select(User).where(User.username == user_data.username)).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="用户名已存在，请更换")
    user_data.create_date = date.today()
    user_data.password = hash_password(user_data.password)
    session.add(user_data)
    session.commit()
    session.refresh(user_data)
    return {"message": "ok", "data": user_data}


@chat_router.post("/", summary="新建聊天会话")
def create_chat(req: SessionCreate, current_user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    new_chat = ChatSession(user_id=current_user.id, title=req.title, create_date=date.today())
    session.add(new_chat)
    session.commit()
    session.refresh(new_chat)
    return new_chat

@chat_router.get("/sessions", summary="获取当前用户所有会话")
def get_user_sessions(current_user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    statement = select(ChatSession).where(ChatSession.user_id == current_user.id).order_by(ChatSession.id.desc())
    return session.exec(statement).all()

@chat_router.get("/{session_id}/messages", summary="获取会话内的所有消息")
def get_session_messages(session_id: int, current_user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    chat_session = session.get(ChatSession, session_id)
    if not chat_session or chat_session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")
    
    statement = select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id)
    return session.exec(statement).all()

@chat_router.put("/{session_id}", summary="重命名会话")
def rename_chat(
    session_id: int, 
    req: SessionRename, 
    current_user: User = Depends(get_current_user), 
    session: Session = Depends(get_session)
):
    chat_session = session.get(ChatSession, session_id)
    if not chat_session or chat_session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="会话不存在或无权操作")
    
    chat_session.title = req.title
    session.add(chat_session)
    session.commit()
    return {"message": "ok"}


@chat_router.delete("/{session_id}", summary="删除会话")
def delete_chat(
    session_id: int, 
    current_user: User = Depends(get_current_user), 
    session: Session = Depends(get_session)
):
    chat_session = session.get(ChatSession, session_id)
    if not chat_session or chat_session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="会话不存在或无权操作")
    
    session.delete(chat_session)
    session.commit()
    return {"message": "ok"}

@chat_router.post("/getMessageWeb", summary="获取智能体回复并入库")
async def get_message_web(
    request: ChatRequest, 
    current_user: User = Depends(get_current_user), 
    session: Session = Depends(get_session)
):
    if not request.userMessage.strip():
        raise HTTPException(status_code=400, detail="消息内容不能为空")

    chat_session = session.get(ChatSession, request.session_id)
    if not chat_session or chat_session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="会话不存在")

    user_msg_db = ChatMessage(role="user", content=request.userMessage, session_id=request.session_id, create_date=date.today())
    session.add(user_msg_db)
    session.commit()

    def generate():
        full_response = ""
        try:
            response = answer(request.userMessage, request.history, request.mode)
            if hasattr(response, '__iter__') and not isinstance(response, (str, bytes)):
                for chunk in response:
                    try:
                        content = None
                        if hasattr(chunk, 'choices') and len(chunk.choices) > 0:
                            delta = chunk.choices[0].delta
                            if hasattr(delta, 'content') and delta.content:
                                content = delta.content
                            elif hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                                content = delta.reasoning_content
                        if content:
                            full_response += content 
                            yield content.encode('utf-8')
                    except Exception as chunk_error:
                        continue
            else:
                response_text = str(response)
                full_response = response_text
                chunk_size = 10
                for i in range(0, len(response_text), chunk_size):
                    yield response_text[i:i + chunk_size].encode('utf-8')

        except Exception as e:
            yield f"\n\n[系统错误: {str(e)}]".encode('utf-8')
        finally:
            if full_response.strip():
                ai_msg_db = ChatMessage(role="assistant", content=full_response, session_id=request.session_id, create_date=date.today())
                session.add(ai_msg_db)
                session.commit()

    return StreamingResponse(generate(), media_type='text/plain', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

# ==========================================
# 5. 主应用 (FastAPI App)
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("static", exist_ok=True)
    SQLModel.metadata.create_all(engine)
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(user_router, prefix="/api/user", tags=["用户操作"])
app.include_router(login_router, prefix="/api/login", tags=["登录"])
app.include_router(chat_router, prefix="/api/chat", tags=["聊天操作"])

@app.get("/login")
async def login_page(): return FileResponse("static/login.html")

@app.get("/register")
async def register_page(): return FileResponse("static/register.html")

@app.get("/")
async def chat_page(): return FileResponse("static/chat.html")

@app.get("/graph")
async def graph_page(): return FileResponse("static/graph.html")

@app.get("/api/graph/data", summary="获取知识图谱可视化数据")
async def graph_data(keyword: str = "", max_nodes: int = 300):
    kg_path = os.environ.get("KG_INDEX_PATH", os.path.join("main", "model", "kg_index.json"))
    if not os.path.exists(kg_path):
        return JSONResponse(
            status_code=404,
            content={"message": f"知识图谱索引不存在: {kg_path}，请先执行 python generateData.py"},
        )

    with open(kg_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data.get("graph", {}).get("nodes", [])
    edges = data.get("graph", {}).get("edges", [])
    chunks = data.get("chunks", [])
    query = keyword.strip()

    if query:
        keep_chunk_ids = {
            item["id"]
            for item in chunks
            if query in item.get("text", "") or query in "".join(item.get("keywords", []))
        }
        keep_node_ids = set(keep_chunk_ids)
        for edge in edges:
            if edge.get("source") in keep_chunk_ids:
                keep_node_ids.add(edge.get("target"))
        filtered_nodes = [n for n in nodes if n.get("id") in keep_node_ids]
        filtered_edges = [e for e in edges if e.get("source") in keep_node_ids and e.get("target") in keep_node_ids]
    else:
        filtered_nodes = nodes
        filtered_edges = edges

    filtered_nodes = filtered_nodes[:max_nodes]
    allowed_ids = {n["id"] for n in filtered_nodes}
    filtered_edges = [
        e for e in filtered_edges if e.get("source") in allowed_ids and e.get("target") in allowed_ids
    ]

    return {"meta": data.get("meta", {}), "nodes": filtered_nodes, "edges": filtered_edges}

app.mount("/", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5666)