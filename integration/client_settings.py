"""Native connection and lifecycle windows. Credentials live only in memory."""
def collect_settings():
    import os
    import tkinter as tk
    from tkinter import ttk
    try:
        root=tk.Tk()
    except tk.TclError as error:
        raise RuntimeError('当前没有可用桌面；请用 --config 或 --mode 参数启动。') from error
    root.title('时空镜 · 连接生成服务');root.geometry('550x465')
    frame=ttk.Frame(root,padding=22);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='填写自有HTTPS服务，或选择SSH连接开发服务器。',wraplength=480).pack(anchor='w')
    mode=tk.StringVar(value='direct');address=tk.StringVar(value='https://')
    token=tk.StringVar(value=os.environ.get('FACE_AGE_CLIENT_API_TOKEN',''))
    legacy=tk.BooleanVar(value=False);remote=tk.StringVar(value='65512');page=tk.StringVar(value='16512')
    ttk.Combobox(frame,textvariable=mode,values=['direct','ssh'],state='readonly').pack(fill='x',pady=12)
    ttk.Label(frame,text='HTTPS根地址 / SSH Host别名').pack(anchor='w');ttk.Entry(frame,textvariable=address).pack(fill='x')
    ttk.Label(frame,text='服务令牌（仅内存；SSH开发环境可留空）').pack(anchor='w',pady=(12,0));ttk.Entry(frame,textvariable=token,show='•').pack(fill='x')
    row=ttk.Frame(frame);row.pack(fill='x',pady=12)
    for label,value in [('SSH远端端口',remote),('本机网页端口',page)]:
        ttk.Label(row,text=label).pack(side='left',padx=4);ttk.Entry(row,textvariable=value,width=7).pack(side='left',padx=4)
    ttk.Checkbutton(frame,text='兼容旧开发服务（没有v1接口时手动勾选）',variable=legacy).pack(anchor='w')
    result=[]
    def accept():
        os.environ['FACE_AGE_CLIENT_API_TOKEN']=token.get().strip()
        result.append(dict(mode=mode.get(),direct_url=address.get().strip() if mode.get()=='direct' else None,
                           host=address.get().strip() if mode.get()=='ssh' else None,
                           remote_port=remote.get(),page_port=page.get(),legacy_api=legacy.get()))
        root.destroy()
    ttk.Button(frame,text='连接并打开浏览器',command=accept).pack(pady=20)
    root.mainloop();return result[0] if result else None


class ConnectionWindow:
    def __init__(self,url):
        import tkinter as tk
        from tkinter import ttk
        import webbrowser
        self.root=tk.Tk();self.root.title('时空镜 · 已连接');self.alive=True
        frame=ttk.Frame(self.root,padding=22);frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='服务已连接。拍摄和查看在浏览器中进行。').pack(pady=8)
        ttk.Button(frame,text='重新打开网页',command=lambda:webbrowser.open(url)).pack(pady=8)
        ttk.Label(frame,text='关闭此窗口结束本机客户端，不停止远端GPU服务。').pack(pady=8)
        ttk.Button(frame,text='结束客户端',command=self.close).pack(pady=8)
        self.root.protocol('WM_DELETE_WINDOW',self.close)

    def pulse(self):
        if self.alive:self.root.update()
        return self.alive

    def close(self):
        if self.alive:self.alive=False;self.root.destroy()
