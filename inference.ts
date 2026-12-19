import type * as carrotmodelinterface from './src/ts/carrot-model.d.ts'



type CLI_Args = {
    modelfile:  string
}

function parse_cli_args(): CLI_Args|Error {
    const error = new Error('inference.ts <path/to/bundled-model.js>')
    if(Deno.args.length < 1)
        return error

    return {
        modelfile:  Deno.args[0]!,
    }
}


async function main(args:CLI_Args): Promise<void|Error> {
    if(! is_importable(args.modelfile))
        return new Error(
            `Path "${args.modelfile}" is not importable.` 
            + 'You might need to add "./" or it doesnt exist.'
        )
        
    const modelmodule:typeof carrotmodelinterface = await import(args.modelfile)

    const model:carrotmodelinterface.CARROT_Model|Error = 
        await modelmodule.initialize()
    if(model instanceof Error)
        return model as Error
    
    const output:Error|carrotmodelinterface.CARROT_Output = 
        await model.process_image(new File([], 'image.jpg'), 1000)
    if(output instanceof Error)
        return output as Error

    console.log('>>>', output)
}


function is_importable(path: string): boolean {
    if(!path.startsWith('./') && !path.startsWith('/'))
        return false

    return Deno.statSync(path).isFile
}
  



if(import.meta.main) {
    const args:CLI_Args|Error = parse_cli_args()
    if(args instanceof Error) {
        console.log(args.message)
        Deno.exit(1)
    }

    const status:Error|void = await main(args)
    if(status instanceof Error) {
        console.log(`ERROR: ${status.message}`)
        Deno.exit(1)
    }
    console.log('done')
}


